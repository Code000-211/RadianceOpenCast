/* ocast_v7_gateway.cpp -- Zero-dependency C++17 OpenCAST v7.0 System-1 Live Gateway. */
#include "ocast_v7_gateway.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace ocast {
namespace v7 {

namespace {

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return out;
}

std::string trim_ws(std::string_view sv) {
    size_t a = 0, b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

bool is_word_char(unsigned char c) {
    return std::isalnum(c) != 0 || c == '_';
}

/* Word-boundary aware match for alphanumeric tokens (prevents "arc" matching "search"
 * or "rust" matching "trust"); falls back to substring for punctuation tokens like "c++", "[[0". */
bool contains_token(const std::string& hay, std::string_view needle) {
    if (needle.empty()) return false;
    const bool left_word  = is_word_char(static_cast<unsigned char>(needle.front()));
    const bool right_word = is_word_char(static_cast<unsigned char>(needle.back()));
    size_t pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) {
        bool ok_l = !left_word || pos == 0 || !is_word_char(static_cast<unsigned char>(hay[pos - 1]));
        size_t end = pos + needle.size();
        bool ok_r = !right_word || end >= hay.size() || !is_word_char(static_cast<unsigned char>(hay[end]));
        if (ok_l && ok_r) return true;
        ++pos;
    }
    return false;
}

bool contains_any(const std::string& hay, std::initializer_list<const char*> needles) {
    for (const char* nd : needles) {
        if (contains_token(hay, nd)) return true;
    }
    return false;
}

/* Return a chunk length <= max_bytes that never splits a multi-byte UTF-8 sequence. */
size_t utf8_safe_chunk_len(const std::string& s, size_t start, size_t max_bytes) {
    size_t rem = s.size() - start;
    if (rem <= max_bytes) return rem;
    size_t end = start + max_bytes;
    while (end > start && (static_cast<unsigned char>(s[end]) & 0xC0u) == 0x80u) {
        --end;
    }
    return (end > start) ? (end - start) : max_bytes;
}

/* Anchored case-insensitive HTTP header lookup (matches full header name at line start). */
bool find_http_header(const std::string& hdr_block, std::string_view name_lower, std::string* val_out) {
    size_t pos = 0;
    while (pos < hdr_block.size()) {
        size_t eol = hdr_block.find("\r\n", pos);
        if (eol == std::string::npos) eol = hdr_block.size();
        std::string_view line(hdr_block.data() + pos, eol - pos);
        size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            std::string key = to_lower_ascii(trim_ws(line.substr(0, colon)));
            if (key == name_lower) {
                if (val_out) *val_out = trim_ws(line.substr(colon + 1));
                return true;
            }
        }
        pos = (eol < hdr_block.size()) ? (eol + 2) : hdr_block.size();
    }
    return false;
}

/* Decode an HTTP/1.1 chunked request body incrementally. Returns:
 *   1 = complete (decoded into *out), 0 = need more bytes, -1 = malformed/too large. */
int decode_chunked_body(const std::string& raw, size_t start, size_t max_bytes, std::string* out) {
    out->clear();
    size_t pos = start;
    while (true) {
        size_t crlf = raw.find("\r\n", pos);
        if (crlf == std::string::npos) return 0;
        std::string hex_s = trim_ws(std::string_view(raw.data() + pos, crlf - pos));
        size_t semi = hex_s.find(';');
        if (semi != std::string::npos) hex_s = trim_ws(std::string_view(hex_s.data(), semi));
        if (hex_s.empty()) return -1;
        char* endp = nullptr;
        errno = 0;
        unsigned long long sz = std::strtoull(hex_s.c_str(), &endp, 16);
        if (errno != 0 || endp != hex_s.c_str() + hex_s.size()) return -1;
        pos = crlf + 2;
        if (sz == 0) {
            /* Expect trailing CRLF (or trailers ending in CRLFCRLF). */
            if (pos + 2 <= raw.size() && raw[pos] == '\r' && raw[pos + 1] == '\n') return 1;
            if (raw.find("\r\n\r\n", pos) != std::string::npos) return 1;
            return 0;
        }
        if (sz > max_bytes || out->size() + static_cast<size_t>(sz) > max_bytes) return -1;
        if (pos + static_cast<size_t>(sz) + 2 > raw.size()) return 0;
        out->append(raw, pos, static_cast<size_t>(sz));
        pos += static_cast<size_t>(sz);
        if (raw[pos] != '\r' || raw[pos + 1] != '\n') return -1;
        pos += 2;
    }
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

/* Minimal RFC-8259 string parser starting at opening '"'. Advances *pos past closing '"'. */
bool parse_json_string(const std::string& s, size_t* pos, std::string* out) {
    size_t i = *pos;
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    std::string res;
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') {
            *pos = i;
            if (out) *out = std::move(res);
            return true;
        }
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            switch (e) {
                case '"':  res.push_back('"'); break;
                case '\\': res.push_back('\\'); break;
                case '/':  res.push_back('/'); break;
                case 'b':  res.push_back('\b'); break;
                case 'f':  res.push_back('\f'); break;
                case 'n':  res.push_back('\n'); break;
                case 'r':  res.push_back('\r'); break;
                case 't':  res.push_back('\t'); break;
                case 'u':
                    if (i + 4 <= s.size()) {
                        unsigned code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[i++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + h - 'A');
                        }
                        if (code < 0x80) {
                            res.push_back(static_cast<char>(code));
                        } else if (code < 0x800) {
                            res.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            res.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            res.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            res.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            res.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                    }
                    break;
                default: res.push_back(e); break;
            }
        } else {
            res.push_back(c);
        }
    }
    return false;
}

void skip_ws(const std::string& s, size_t* pos) {
    while (*pos < s.size() && std::isspace(static_cast<unsigned char>(s[*pos]))) ++(*pos);
}

/* Skip any JSON value starting at *pos; returns start..end slice. */
bool skip_json_value(const std::string& s, size_t* pos, size_t* out_start = nullptr, size_t* out_end = nullptr) {
    skip_ws(s, pos);
    if (*pos >= s.size()) return false;
    const size_t st = *pos;
    char c = s[*pos];
    if (c == '"') {
        if (!parse_json_string(s, pos, nullptr)) return false;
    } else if (c == '{' || c == '[') {
        char open_ch = c, close_ch = (c == '{') ? '}' : ']';
        int depth = 0;
        bool in_str = false;
        while (*pos < s.size()) {
            char ch = s[*pos];
            if (in_str) {
                if (ch == '\\' && *pos + 1 < s.size()) {
                    *pos += 2;
                    continue;
                }
                if (ch == '"') in_str = false;
            } else {
                if (ch == '"') in_str = true;
                else if (ch == open_ch) ++depth;
                else if (ch == close_ch) {
                    --depth;
                    if (depth == 0) {
                        ++(*pos);
                        break;
                    }
                }
            }
            ++(*pos);
        }
        if (depth != 0) return false;
    } else {
        while (*pos < s.size()) {
            char ch = s[*pos];
            if (ch == ',' || ch == '}' || ch == ']' || std::isspace(static_cast<unsigned char>(ch))) break;
            ++(*pos);
        }
    }
    if (out_start) *out_start = st;
    if (out_end) *out_end = *pos;
    return true;
}

/* Find top-level key in a JSON object string; returns raw JSON slice of value. */
bool json_find_top_key(const std::string& obj, std::string_view key, std::string* raw_val) {
    size_t i = 0;
    skip_ws(obj, &i);
    if (i >= obj.size() || obj[i] != '{') return false;
    ++i;
    while (i < obj.size()) {
        skip_ws(obj, &i);
        if (i >= obj.size() || obj[i] == '}') return false;
        if (obj[i] == ',') { ++i; continue; }
        std::string k;
        if (!parse_json_string(obj, &i, &k)) return false;
        skip_ws(obj, &i);
        if (i >= obj.size() || obj[i] != ':') return false;
        ++i;
        size_t vs = 0, ve = 0;
        if (!skip_json_value(obj, &i, &vs, &ve)) return false;
        if (k == key) {
            if (raw_val) *raw_val = obj.substr(vs, ve - vs);
            return true;
        }
    }
    return false;
}

bool json_get_string(const std::string& obj, std::string_view key, std::string* out) {
    std::string raw;
    if (!json_find_top_key(obj, key, &raw)) return false;
    size_t p = 0;
    return parse_json_string(raw, &p, out);
}

bool json_get_int(const std::string& obj, std::string_view key, int* out) {
    std::string raw;
    if (!json_find_top_key(obj, key, &raw)) return false;
    std::string t = trim_ws(raw);
    if (t.empty() || t == "null") return false;
    char* endp = nullptr;
    long v = std::strtol(t.c_str(), &endp, 10);
    if (endp == t.c_str()) return false;
    if (out) *out = static_cast<int>(v);
    return true;
}

bool json_get_double(const std::string& obj, std::string_view key, double* out) {
    std::string raw;
    if (!json_find_top_key(obj, key, &raw)) return false;
    std::string t = trim_ws(raw);
    if (t.empty() || t == "null") return false;
    char* endp = nullptr;
    double v = std::strtod(t.c_str(), &endp);
    if (endp == t.c_str()) return false;
    if (out) *out = v;
    return true;
}

bool json_get_bool(const std::string& obj, std::string_view key, bool* out) {
    std::string raw;
    if (!json_find_top_key(obj, key, &raw)) return false;
    std::string t = trim_ws(raw);
    if (t == "true") { if (out) *out = true; return true; }
    if (t == "false") { if (out) *out = false; return true; }
    return false;
}

/* Split top-level elements of a JSON array string. */
std::vector<std::string> json_array_elements(const std::string& arr) {
    std::vector<std::string> elems;
    size_t i = 0;
    skip_ws(arr, &i);
    if (i >= arr.size() || arr[i] != '[') return elems;
    ++i;
    while (i < arr.size()) {
        skip_ws(arr, &i);
        if (i >= arr.size() || arr[i] == ']') break;
        if (arr[i] == ',') { ++i; continue; }
        size_t s = 0, e = 0;
        if (!skip_json_value(arr, &i, &s, &e)) break;
        elems.push_back(arr.substr(s, e - s));
    }
    return elems;
}

/* Extract the last user message text + total context length from a `messages` JSON array. */
std::pair<std::string, size_t> extract_prompt_info(const std::string& messages_raw) {
    std::string last_user;
    size_t total_chars = 0;
    for (const auto& el : json_array_elements(messages_raw)) {
        std::string role;
        json_get_string(el, "role", &role);
        std::string content_raw;
        std::string content_str;
        if (json_get_string(el, "content", &content_str)) {
            total_chars += content_str.size();
            if (role == "user") last_user = content_str;
        } else if (json_find_top_key(el, "content", &content_raw) && !content_raw.empty() && content_raw[0] == '[') {
            std::string joined;
            for (const auto& part : json_array_elements(content_raw)) {
                std::string txt;
                if (json_get_string(part, "text", &txt)) {
                    if (!joined.empty()) joined.push_back('\n');
                    joined += txt;
                }
            }
            total_chars += joined.size();
            if (role == "user") last_user = joined;
        }
    }
    return {last_user, total_chars};
}

/* Build an OpenAI chat/completions JSON body preserving raw `messages`, `tools`, sampling params,
 * optional `max_tokens` (omitted when < 0 for `--no-cap`!), optional assistant `reasoning_content`
 * prefill continuation, and `logprobs=true`. */
std::string build_upstream_body(
    const std::string& model,
    const std::string& messages_raw,
    const std::string& assistant_prefill_rc,
    const std::string& tools_raw,
    double temperature,
    double top_p,
    int top_k,
    int seed,
    bool has_seed,
    int max_tokens,
    const std::string& reasoning_effort,
    bool want_logprobs,
    int top_logprobs,
    const std::string& response_format_raw = ""
) {
    std::string msgs = trim_ws(messages_raw);
    if (!assistant_prefill_rc.empty() && msgs.size() >= 2 && msgs.back() == ']') {
        msgs.pop_back();
        msgs = trim_ws(msgs);
        if (msgs.size() > 1 && msgs.back() != '[') msgs += ",";
        msgs += "{\"role\":\"assistant\",\"reasoning_content\":\"";
        msgs += json_escape(assistant_prefill_rc);
        msgs += "\",\"content\":\"\"}]";
    }
    std::ostringstream os;
    os << "{\"model\":\"" << json_escape(model) << "\""
       << ",\"messages\":" << msgs
       << ",\"temperature\":" << temperature
       << ",\"top_p\":" << top_p
       << ",\"top_k\":" << top_k
       << ",\"stream\":true"
       << ",\"stream_options\":{\"include_usage\":true}";
    if (has_seed) os << ",\"seed\":" << seed;
    if (max_tokens >= 0) os << ",\"max_tokens\":" << std::max(1, max_tokens);
    if (!tools_raw.empty()) os << ",\"tools\":" << tools_raw;
    if (!response_format_raw.empty()) os << ",\"response_format\":" << response_format_raw;
    if (!reasoning_effort.empty()) os << ",\"reasoning_effort\":\"" << json_escape(reasoning_effort) << "\"";
    if (want_logprobs) {
        os << ",\"logprobs\":true,\"top_logprobs\":" << std::max(1, std::min(20, top_logprobs));
    }
    os << "}";
    return os.str();
}

/* Append a neutral role-relabeled user repair turn for strict JSON structural repair. */
std::string append_json_repair_turn(
    const std::string& messages_raw,
    const std::string& prev_content,
    const std::string& json_err
) {
    std::string msgs = trim_ws(messages_raw);
    if (msgs.size() < 2 || msgs.front() != '[' || msgs.back() != ']') {
        msgs = "[]";
    }
    bool last_is_assistant = false;
    auto elems = json_array_elements(msgs);
    if (!elems.empty()) {
        std::string last_role;
        if (json_get_string(elems.back(), "role", &last_role) &&
            to_lower_ascii(trim_ws(last_role)) == "assistant") {
            last_is_assistant = true;
        }
    }
    msgs.pop_back();
    msgs = trim_ws(msgs);
    if (msgs.size() > 1 && msgs.back() != '[') msgs += ",";
    const std::string reason = json_err.empty() ? "invalid JSON syntax" : json_err;
    const std::string cue =
        "Your previous response had invalid JSON syntax (" + reason +
        "). Return ONLY valid JSON preserving your verified answer, with no markdown fences or commentary.";
    if (!last_is_assistant) {
        msgs += "{\"role\":\"assistant\",\"content\":\"" + json_escape(prev_content) + "\"},";
    }
    msgs += "{\"role\":\"user\",\"content\":\"" + json_escape(cue) + "\"}]";
    return msgs;
}

bool has_unclosed_think_tag(const std::string& text) {
    if (text.empty()) return false;
    std::string low = to_lower_ascii(text);
    /* Only consider `<think>` / `[think]` tags at start-of-string or line start (ignoring spaces/tabs)
     * so literal tags inside JSON strings or inline prose do not false-trigger Case A. */
    size_t last_open = std::string::npos;
    size_t pos = 0;
    while (pos < low.size()) {
        size_t s = pos;
        while (s < low.size() && (low[s] == ' ' || low[s] == '\t' || low[s] == '\r')) ++s;
        if (low.compare(s, 7, "<think>") == 0 || low.compare(s, 7, "[think]") == 0) {
            last_open = s;
        }
        size_t nl = low.find('\n', pos);
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    if (last_open == std::string::npos) return false;
    size_t c1 = low.rfind("</think>");
    size_t c2 = low.rfind("[/think]");
    size_t last_close = std::string::npos;
    if (c1 != std::string::npos && (c2 == std::string::npos || c1 > c2)) last_close = c1;
    else if (c2 != std::string::npos) last_close = c2;
    return (last_close == std::string::npos || last_open > last_close);
}

std::string strip_leading_think_open(const std::string& text) {
    size_t s = 0;
    while (s < text.size() && std::isspace(static_cast<unsigned char>(text[s]))) ++s;
    std::string low = to_lower_ascii(std::string_view(text.data() + s, std::min<size_t>(7, text.size() - s)));
    if (low == "<think>" || low == "[think]") {
        s += 7;
        while (s < text.size() && (text[s] == ' ' || text[s] == '\t' || text[s] == '\r' || text[s] == '\n')) ++s;
        return text.substr(s);
    }
    return text;
}

std::string unwrap_json_fence(const std::string& text) {
    auto trim_rfc_ws = [](std::string_view sv) -> std::string_view {
        size_t a = 0, b = sv.size();
        while (a < b && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
        while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
        return sv.substr(a, b - a);
    };
    std::string_view sv = trim_rfc_ws(text);
    if (sv.size() >= 7 && sv.compare(0, 3, "```") == 0 && sv.compare(sv.size() - 3, 3, "```") == 0) {
        size_t nl = sv.find('\n');
        if (nl != std::string_view::npos && sv.size() > nl + 3) {
            std::string lang = to_lower_ascii(trim_rfc_ws(sv.substr(3, nl - 3)));
            if (lang.empty() || lang == "json") {
                return std::string(trim_rfc_ws(sv.substr(nl + 1, sv.size() - 3 - (nl + 1))));
            }
        }
    }
    return std::string(sv);
}

bool is_rfc8259_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool is_hex_digit(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

/* Strict RFC 8259 recursive-descent validator with nesting depth cap. */
struct StrictJsonValidator {
    static constexpr int kMaxDepth = 64;

    const char* s     = nullptr;
    size_t      n     = 0;
    size_t      i     = 0;
    int         depth = 0;
    std::string err;

    bool fail(const std::string& msg) {
        if (err.empty()) {
            err = msg + " at offset " + std::to_string(i);
        }
        return false;
    }

    void ws() {
        while (i < n && is_rfc8259_ws(s[i])) ++i;
    }

    bool parse_string() {
        if (i >= n || s[i] != '"') return fail("expected '\"'");
        ++i;
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c == '"') { ++i; return true; }
            if (c < 0x20u) return fail("unescaped control character in string");
            ++i;
            if (c == '\\') {
                if (i >= n) return fail("unterminated escape sequence");
                char e = s[i];
                switch (e) {
                    case '"': case '\\': case '/': case 'b':
                    case 'f': case 'n':  case 'r': case 't':
                        ++i;
                        break;
                    case 'u':
                        ++i;
                        if (i + 4 > n) return fail("truncated \\u escape");
                        for (int k = 0; k < 4; ++k) {
                            if (!is_hex_digit(s[i + k])) return fail("invalid hex digit in \\u escape");
                        }
                        i += 4;
                        break;
                    default:
                        return fail("invalid escape character");
                }
            }
        }
        return fail("unterminated string");
    }

    bool parse_number() {
        if (i < n && s[i] == '-') ++i;
        if (i >= n) return fail("invalid number");
        if (s[i] == '0') {
            ++i;
            if (i < n && s[i] >= '0' && s[i] <= '9') return fail("leading zero in number");
        } else if (s[i] >= '1' && s[i] <= '9') {
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        } else {
            return fail("invalid number");
        }
        if (i < n && s[i] == '.') {
            ++i;
            if (i >= n || s[i] < '0' || s[i] > '9') return fail("missing fractional digits");
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
            if (i >= n || s[i] < '0' || s[i] > '9') return fail("missing exponent digits");
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        return true;
    }

    bool parse_object() {
        if (++depth > kMaxDepth) return fail("nesting depth exceeded");
        ++i; /* '{' */
        ws();
        if (i < n && s[i] == '}') { ++i; --depth; return true; }
        while (true) {
            ws();
            if (!parse_string()) return false;
            ws();
            if (i >= n || s[i] != ':') return fail("expected ':' after object key");
            ++i;
            if (!parse_value()) return false;
            ws();
            if (i >= n) return fail("unterminated object");
            if (s[i] == '}') { ++i; --depth; return true; }
            if (s[i] == ',') { ++i; continue; }
            return fail("expected ',' or '}' in object");
        }
    }

    bool parse_array() {
        if (++depth > kMaxDepth) return fail("nesting depth exceeded");
        ++i; /* '[' */
        ws();
        if (i < n && s[i] == ']') { ++i; --depth; return true; }
        while (true) {
            if (!parse_value()) return false;
            ws();
            if (i >= n) return fail("unterminated array");
            if (s[i] == ']') { ++i; --depth; return true; }
            if (s[i] == ',') { ++i; continue; }
            return fail("expected ',' or ']' in array");
        }
    }

    bool parse_value() {
        ws();
        if (i >= n) return fail("unexpected end of JSON input");
        char c = s[i];
        if (c == '"') return parse_string();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        if (c == 't' && i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) { i += 4; return true; }
        if (c == 'f' && i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) { i += 5; return true; }
        if (c == 'n' && i + 4 <= n && std::memcmp(s + i, "null", 4) == 0) { i += 4; return true; }
        return fail("unexpected token");
    }
};

constexpr const char* kDeepConfPivotCue =
    "\nWait \xE2\x80\x94 my recent reasoning steps show low confidence and may be looping. "
    "Let me step back, re-check the core constraints from scratch, and take a cleaner, direct path.\n";

bool send_all(int fd, const void* data, size_t len) {
    const char* p = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, kSendFlags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

int connect_tcp(const std::string& host, int port, int timeout_sec) {
    struct addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    std::string port_s = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) return -1;
    int fd = -1;
    for (struct addrinfo* rp = res; rp; rp = rp->ai_next) {
        fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv{};
        tv.tv_sec = timeout_sec;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (::connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) break;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    return fd;
}

struct PassResult {
    std::string                   content;
    std::string                   reasoning;
    std::string                   safe_reasoning;
    std::string                   tool_calls_raw; /* JSON array if tool_calls arrived */
    std::string                   finish_reason = "stop";
    std::string                   abort_reason;
    int                           prompt_tokens = 0;
    int                           cached_tokens = 0;
    bool                          has_cached_tokens = false;
    int                           completion_tokens = 0;
    int                           reasoning_tokens = -1;
    int                           think_tok_est = 0;
    int                           ans_tok_est = 0;
    std::vector<TokenLogprobInfo> ans_logprobs;
    bool                          saw_sse_done = false;
    bool                          ok = false;
    std::string                   error;
};

struct ToolCallAccum {
    std::string id;
    std::string type = "function";
    std::string name;
    std::string arguments;
};

/* Parse OpenAI `logprobs.content` (or fallback `reasoning_content`/`reasoning`) array from an SSE chunk. */
std::vector<TokenLogprobInfo> parse_chunk_logprobs(const std::string& choice_raw) {
    std::vector<TokenLogprobInfo> out;
    std::string lp_obj, lp_content;
    if (!json_find_top_key(choice_raw, "logprobs", &lp_obj)) return out;
    if (trim_ws(lp_obj) == "null" || lp_obj.empty() || lp_obj[0] != '{') return out;
    auto has_nonempty_arr = [](const std::string& s) {
        std::string t = trim_ws(s);
        return t.size() >= 2 && t.front() == '[' && t.back() == ']' && !json_array_elements(t).empty();
    };
    if (!json_find_top_key(lp_obj, "content", &lp_content) || !has_nonempty_arr(lp_content)) {
        if (!json_find_top_key(lp_obj, "reasoning_content", &lp_content) || !has_nonempty_arr(lp_content)) {
            if (!json_find_top_key(lp_obj, "reasoning", &lp_content) || !has_nonempty_arr(lp_content)) {
                return out;
            }
        }
    }
    for (const auto& item : json_array_elements(lp_content)) {
        TokenLogprobInfo info{};
        double lp = 0.0;
        if (!json_get_double(item, "logprob", &lp) || !std::isfinite(lp)) continue;
        info.logprob = lp;
        std::string top_arr;
        if (json_find_top_key(item, "top_logprobs", &top_arr)) {
            for (const auto& t : json_array_elements(top_arr)) {
                double tlp = -30.0;
                if (json_get_double(t, "logprob", &tlp) && std::isfinite(tlp)) info.top_logprobs.push_back(tlp);
            }
        }
        out.push_back(std::move(info));
    }
    return out;
}

/* Stream a single POST /v1/chat/completions pass from upstream Radiance, with optional
 * DeepConf sliding-window collapse monitor, DEER marker trigger, and s1 thinking-token abort. */
PassResult stream_upstream_pass(
    const std::string& host,
    int port,
    const std::string& json_body,
    int timeout_sec,
    int think_abort_at,        /* <0 disables s1 abort */
    bool enable_deer_trigger,
    int deer_min_think_tok,
    int prior_think_tok,
    const std::atomic<bool>* cancel_flag = nullptr,
    const std::atomic<bool>* stop_flag = nullptr,
    const DeepConfConfig* deepconf_cfg = nullptr,
    int deepconf_max_abort_tok = -1,
    const std::function<bool(const std::string&)>& live_sse_cb = nullptr
) {
    PassResult pr;
    if ((cancel_flag && cancel_flag->load(std::memory_order_acquire)) ||
        (stop_flag && stop_flag->load(std::memory_order_acquire))) {
        pr.error = "request cancelled";
        return pr;
    }
    int fd = connect_tcp(host, port, timeout_sec);
    if (fd < 0) {
        pr.error = "failed to connect to upstream " + host + ":" + std::to_string(port);
        return pr;
    }

    std::ostringstream req;
    req << "POST /v1/chat/completions HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Accept: text/event-stream\r\n"
        << "Connection: close\r\n"
        << "Content-Length: " << json_body.size() << "\r\n\r\n"
        << json_body;
    std::string req_s = req.str();
    if (!send_all(fd, req_s.data(), req_s.size())) {
        ::close(fd);
        pr.error = "failed sending request to upstream";
        return pr;
    }

    std::string buf;
    bool headers_done = false;
    bool chunked = false;
    int http_status = 200;
    std::string sse_buf;
    std::string recent_tail;
    std::vector<ToolCallAccum> tc_accum;
    bool aborted = false;
    bool saw_sse_done = false;
    bool saw_finish_reason = false;
    DeepConfTracker dc_tracker(deepconf_cfg ? *deepconf_cfg : DeepConfConfig{});

    static const char* kDeerMarkers[] = {
        "\nWait", "\nAlternatively", "\nLet me double-check",
        "\nLet's double check", "\nHold on", "Wait, let me"
    };

    auto process_sse_line = [&](const std::string& line) {
        if (aborted) return;
        std::string t = trim_ws(line);
        if (t.rfind("data:", 0) != 0) return;
        std::string data = trim_ws(t.substr(5));
        if (data.empty()) return;
        if (data == "[DONE]") {
            saw_sse_done = true;
            if (live_sse_cb) {
                if (!live_sse_cb(data)) {
                    pr.error = "client disconnected";
                    aborted = true;
                }
            }
            return;
        }

        if (live_sse_cb) {
            if (!live_sse_cb(data)) {
                pr.error = "client disconnected";
                aborted = true;
                return;
            }
        }

        std::string usage_raw;
        if (json_find_top_key(data, "usage", &usage_raw) && !usage_raw.empty() && usage_raw[0] == '{') {
            int pt = 0, ct = 0;
            if (json_get_int(usage_raw, "prompt_tokens", &pt) && pt > 0) pr.prompt_tokens = pt;
            if (json_get_int(usage_raw, "completion_tokens", &ct) && ct > 0) pr.completion_tokens = ct;
            std::string ptd_raw;
            if (json_find_top_key(usage_raw, "prompt_tokens_details", &ptd_raw) &&
                !ptd_raw.empty() && ptd_raw[0] == '{') {
                int cached = 0;
                if (json_get_int(ptd_raw, "cached_tokens", &cached) && cached >= 0) {
                    pr.cached_tokens = cached;
                    pr.has_cached_tokens = true;
                }
            }
            std::string ctd_raw;
            if (json_find_top_key(usage_raw, "completion_tokens_details", &ctd_raw) &&
                !ctd_raw.empty() && ctd_raw[0] == '{') {
                int rtok = -1;
                if (json_get_int(ctd_raw, "reasoning_tokens", &rtok) && rtok >= 0) {
                    pr.reasoning_tokens = rtok;
                }
            }
        }

        std::string choices_raw;
        if (!json_find_top_key(data, "choices", &choices_raw)) return;
        auto choices = json_array_elements(choices_raw);
        if (choices.empty()) return;
        const std::string& ch0 = choices[0];

        std::string fr;
        if (json_get_string(ch0, "finish_reason", &fr) && !fr.empty()) {
            pr.finish_reason = fr;
            saw_finish_reason = true;
        }
        auto lps = parse_chunk_logprobs(ch0);

        std::string delta_raw;
        if (!json_find_top_key(ch0, "delta", &delta_raw)) return;

        std::string r_tok, c_tok;
        if (!json_get_string(delta_raw, "reasoning_content", &r_tok)) {
            json_get_string(delta_raw, "reasoning", &r_tok);
        }
        json_get_string(delta_raw, "content", &c_tok);

        const bool pure_reasoning_chunk = !r_tok.empty() && pr.content.empty() && c_tok.empty();
        if (!r_tok.empty()) {
            const size_t prev_r_len = pr.reasoning.size();
            const int r_lps_cnt = (c_tok.empty() && !lps.empty()) ? static_cast<int>(lps.size()) : 0;
            pr.reasoning += r_tok;
            pr.think_tok_est += r_lps_cnt > 0 ? r_lps_cnt
                                              : std::max(1, static_cast<int>((r_tok.size() + 3) / 4));
            recent_tail += r_tok;
            if (recent_tail.size() > 64) recent_tail = recent_tail.substr(recent_tail.size() - 64);

            if (deepconf_cfg && pure_reasoning_chunk && !lps.empty()) {
                /* Feed per-token so SpecDec multi-token chunks snapshot exact pre-collapse safe_reasoning_len. */
                const size_t n_lp = lps.size();
                if (n_lp == 1) {
                    if (dc_tracker.feed(lps, pr.reasoning.size(),
                                        prior_think_tok + pr.think_tok_est,
                                        deepconf_max_abort_tok)) {
                        pr.abort_reason = "deepconf_collapse";
                        aborted = true;
                        return;
                    }
                } else {
                    const int base_tok = prior_think_tok + pr.think_tok_est - static_cast<int>(n_lp);
                    for (size_t k = 0; k < n_lp; ++k) {
                        std::vector<TokenLogprobInfo> one(1, lps[k]);
                        const size_t approx_len = prev_r_len + (r_tok.size() * (k + 1)) / n_lp;
                        if (dc_tracker.feed(one, approx_len, base_tok + static_cast<int>(k + 1),
                                            deepconf_max_abort_tok)) {
                            pr.abort_reason = "deepconf_collapse";
                            aborted = true;
                            return;
                        }
                    }
                }
            }

            if (enable_deer_trigger && (prior_think_tok + pr.think_tok_est) >= deer_min_think_tok && pure_reasoning_chunk) {
                for (const char* m : kDeerMarkers) {
                    if (recent_tail.find(m) != std::string::npos) {
                        pr.abort_reason = "deer_probe";
                        aborted = true;
                        return;
                    }
                }
            }
            if (think_abort_at >= 0 && pure_reasoning_chunk && tc_accum.empty() &&
                pr.think_tok_est >= think_abort_at) {
                pr.abort_reason = "s1_think_cap";
                aborted = true;
                return;
            }
        }

        if (!c_tok.empty()) {
            pr.content += c_tok;
            const bool use_lps_for_ans = r_tok.empty() && !lps.empty();
            pr.ans_tok_est += use_lps_for_ans ? static_cast<int>(lps.size())
                                              : std::max(1, static_cast<int>((c_tok.size() + 3) / 4));
            if (use_lps_for_ans) {
                for (auto& it : lps) pr.ans_logprobs.push_back(std::move(it));
            }
        }

        std::string tc_arr;
        if (json_find_top_key(delta_raw, "tool_calls", &tc_arr)) {
            for (const auto& tc : json_array_elements(tc_arr)) {
                int idx = 0;
                json_get_int(tc, "index", &idx);
                if (idx < 0 || idx >= 64) continue;
                if (static_cast<size_t>(idx) >= tc_accum.size()) tc_accum.resize(static_cast<size_t>(idx) + 1);
                std::string id_s, type_s, fn_raw, fn_name, fn_args;
                if (json_get_string(tc, "id", &id_s) && !id_s.empty()) tc_accum[idx].id = id_s;
                if (json_get_string(tc, "type", &type_s) && !type_s.empty()) tc_accum[idx].type = type_s;
                if (json_find_top_key(tc, "function", &fn_raw)) {
                    if (json_get_string(fn_raw, "name", &fn_name)) tc_accum[idx].name += fn_name;
                    if (json_get_string(fn_raw, "arguments", &fn_args)) tc_accum[idx].arguments += fn_args;
                }
            }
        }
    };

    auto feed_sse_bytes = [&](std::string_view chunk) {
        sse_buf.append(chunk.data(), chunk.size());
        size_t nl = 0;
        while (!aborted && (nl = sse_buf.find('\n')) != std::string::npos) {
            std::string line = sse_buf.substr(0, nl);
            sse_buf.erase(0, nl + 1);
            process_sse_line(line);
        }
    };

    /* Incremental HTTP chunked transfer decoder state. */
    size_t chunk_rem = 0;
    bool chunk_need_crlf = false;
    bool chunk_eof = false;
    std::string chunk_raw;

    auto feed_body = [&](std::string_view data) {
        if (!chunked) {
            feed_sse_bytes(data);
            return;
        }
        chunk_raw.append(data.data(), data.size());
        while (!aborted && !chunk_eof) {
            if (chunk_need_crlf) {
                if (chunk_raw.size() < 2) break;
                if (chunk_raw[0] == '\r' && chunk_raw[1] == '\n') chunk_raw.erase(0, 2);
                else if (chunk_raw[0] == '\n') chunk_raw.erase(0, 1);
                chunk_need_crlf = false;
            }
            if (chunk_rem == 0) {
                size_t crlf = chunk_raw.find("\r\n");
                if (crlf == std::string::npos) break;
                std::string hex_s = trim_ws(chunk_raw.substr(0, crlf));
                size_t semi = hex_s.find(';');
                if (semi != std::string::npos) hex_s = trim_ws(hex_s.substr(0, semi));
                chunk_raw.erase(0, crlf + 2);
                if (hex_s.empty()) {
                    pr.error = "malformed upstream chunk header";
                    aborted = true;
                    break;
                }
                char* endp = nullptr;
                errno = 0;
                unsigned long long sz = std::strtoull(hex_s.c_str(), &endp, 16);
                if (errno != 0 || endp != hex_s.c_str() + hex_s.size()) {
                    pr.error = "malformed upstream chunk size";
                    aborted = true;
                    break;
                }
                if (sz == 0) {
                    chunk_eof = true;
                    break;
                }
                chunk_rem = static_cast<size_t>(sz);
            }
            if (chunk_rem > 0) {
                if (chunk_raw.empty()) break;
                size_t take = std::min(chunk_rem, chunk_raw.size());
                feed_sse_bytes(std::string_view(chunk_raw.data(), take));
                chunk_raw.erase(0, take);
                chunk_rem -= take;
                if (chunk_rem == 0) chunk_need_crlf = true;
            }
        }
    };

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(std::max(1, timeout_sec));
    char rbuf[8192];
    while (!aborted && !chunk_eof) {
        if ((cancel_flag && cancel_flag->load(std::memory_order_acquire)) ||
            (stop_flag && stop_flag->load(std::memory_order_acquire))) {
            pr.error = "request cancelled";
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            pr.error = "upstream recv timeout";
            break;
        }
        struct pollfd pfd{};
        pfd.fd     = fd;
        pfd.events = POLLIN;
        int prc = ::poll(&pfd, 1, 250);
        if (prc < 0) {
            if (errno == EINTR) continue;
            pr.error = "upstream poll error";
            break;
        }
        if (prc == 0) continue;

        ssize_t n = ::recv(fd, rbuf, sizeof(rbuf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            pr.error = "upstream recv error";
            break;
        }
        if (n == 0) break;
        if (!headers_done) {
            buf.append(rbuf, static_cast<size_t>(n));
            while (!headers_done) {
                size_t hend = buf.find("\r\n\r\n");
                if (hend == std::string::npos) break;
                std::string hdrs = buf.substr(0, hend);
                if (hdrs.rfind("HTTP/1.", 0) != 0) {
                    pr.error = "invalid upstream HTTP response";
                    aborted = true;
                    break;
                }
                size_t sp1 = hdrs.find(' ');
                http_status = (sp1 != std::string::npos) ? std::atoi(hdrs.c_str() + sp1 + 1) : 0;
                std::string rest = buf.substr(hend + 4);
                buf = std::move(rest);
                if (http_status >= 100 && http_status < 200) {
                    continue; /* Skip 1xx interim responses (e.g. 100 Continue) */
                }
                std::string te_val;
                chunked = find_http_header(hdrs, "transfer-encoding", &te_val) &&
                          (to_lower_ascii(te_val).find("chunked") != std::string::npos);
                headers_done = true;
                if (http_status >= 400) {
                    std::string err_body = buf.substr(0, 2048);
                    while (err_body.size() < 2048) {
                        struct pollfd epfd{};
                        epfd.fd = fd; epfd.events = POLLIN;
                        if (::poll(&epfd, 1, 100) <= 0) break;
                        ssize_t en = ::recv(fd, rbuf, sizeof(rbuf), 0);
                        if (en <= 0) break;
                        err_body.append(rbuf, static_cast<size_t>(en));
                    }
                    pr.error = "upstream HTTP " + std::to_string(http_status) + ": " + err_body.substr(0, 512);
                    aborted = true;
                    break;
                }
                if (!buf.empty()) {
                    std::string initial_body = std::move(buf);
                    buf.clear();
                    feed_body(initial_body);
                }
            }
        } else {
            feed_body(std::string_view(rbuf, static_cast<size_t>(n)));
        }
    }
    ::close(fd);

    if (!sse_buf.empty() && !aborted) process_sse_line(sse_buf);

    if (pr.error.empty() && !aborted) {
        if (!headers_done) {
            pr.error = "upstream closed connection before HTTP headers";
        } else if (!saw_sse_done && !saw_finish_reason && !chunk_eof &&
                   pr.content.empty() && pr.reasoning.empty() && tc_accum.empty()) {
            pr.error = "upstream closed connection prematurely without response";
        }
    }

    if (!tc_accum.empty()) {
        std::ostringstream tcos;
        tcos << "[";
        for (size_t i = 0; i < tc_accum.size(); ++i) {
            if (i > 0) tcos << ",";
            tcos << "{\"id\":\"" << json_escape(tc_accum[i].id)
                 << "\",\"type\":\"" << json_escape(tc_accum[i].type)
                 << "\",\"function\":{\"name\":\"" << json_escape(tc_accum[i].name)
                 << "\",\"arguments\":\"" << json_escape(tc_accum[i].arguments) << "\"}}";
        }
        tcos << "]";
        pr.tool_calls_raw = tcos.str();
    }

    if (pr.abort_reason == "deepconf_collapse") {
        pr.safe_reasoning = dc_tracker.has_safe()
            ? pr.reasoning.substr(0, dc_tracker.safe_reasoning_len())
            : "";
    } else {
        pr.safe_reasoning = pr.reasoning;
    }

    pr.saw_sse_done = saw_sse_done;
    pr.ok = pr.error.empty();
    return pr;
}

}  /* namespace */

/* ================================================================ Pure Public Helpers */

DeepConfTracker::DeepConfTracker(const DeepConfConfig& cfg) : cfg_(cfg) {
    if (cfg_.window < 1) cfg_.window = 1;
    if (cfg_.streak < 1) cfg_.streak = 1;
    win_lps_.reserve(static_cast<size_t>(cfg_.window));
}

bool DeepConfTracker::feed(
    const std::vector<TokenLogprobInfo>& lps,
    size_t reasoning_len_after,
    int total_think_tok,
    int max_abort_tok
) {
    if (triggered_ || lps.empty()) return false;
    for (const auto& it : lps) {
        if (!std::isfinite(it.logprob)) continue;
        win_lps_.push_back(it.logprob);
        if (static_cast<int>(win_lps_.size()) >= cfg_.window) {
            double sum = 0.0;
            for (double v : win_lps_) sum += v;
            const double w_mean = sum / static_cast<double>(win_lps_.size());
            win_lps_.clear();
            if (w_mean >= cfg_.conf_thr) {
                bad_streak_         = 0;
                has_safe_           = true;
                safe_reasoning_len_ = reasoning_len_after;
            } else if (cfg_.min_think_tok <= cfg_.max_think_tok &&
                       total_think_tok >= cfg_.min_think_tok &&
                       total_think_tok <= cfg_.max_think_tok) {
                ++bad_streak_;
                if (bad_streak_ >= cfg_.streak &&
                    (max_abort_tok < 0 || total_think_tok <= max_abort_tok)) {
                    triggered_ = true;
                    return true;
                }
            }
        }
    }
    return false;
}

bool is_strict_json_requested(const std::string& req_body_json) {
    std::string rf_raw;
    if (!json_find_top_key(req_body_json, "response_format", &rf_raw)) return false;
    std::string rf_type;
    if (!json_get_string(rf_raw, "type", &rf_type)) return false;
    std::string low = to_lower_ascii(trim_ws(rf_type));
    return low == "json_object" || low == "json_schema";
}

bool is_json_object_requested(const std::string& req_body_json) {
    std::string rf_raw;
    if (!json_find_top_key(req_body_json, "response_format", &rf_raw)) return false;
    std::string rf_type;
    if (!json_get_string(rf_raw, "type", &rf_type)) return false;
    return to_lower_ascii(trim_ws(rf_type)) == "json_object";
}

bool is_valid_json_document(const std::string& text, std::string* err_out) {
    if (err_out) err_out->clear();
    auto trim_rfc_ws = [](std::string_view sv) -> std::string_view {
        size_t a = 0, b = sv.size();
        while (a < b && is_rfc8259_ws(sv[a])) ++a;
        while (b > a && is_rfc8259_ws(sv[b - 1])) --b;
        return sv.substr(a, b - a);
    };
    std::string_view sv = trim_rfc_ws(text);
    if (sv.empty()) {
        if (err_out) *err_out = "empty JSON document";
        return false;
    }
    /* Strip optional outer markdown ```json / ``` fence if both opening and closing fences match. */
    if (sv.size() >= 7 && sv.compare(0, 3, "```") == 0) {
        size_t nl = sv.find('\n');
        if (nl != std::string_view::npos && sv.size() > nl + 3 &&
            sv.compare(sv.size() - 3, 3, "```") == 0) {
            std::string lang = to_lower_ascii(trim_rfc_ws(sv.substr(3, nl - 3)));
            if (lang.empty() || lang == "json") {
                sv = trim_rfc_ws(sv.substr(nl + 1, sv.size() - 3 - (nl + 1)));
                if (sv.empty()) {
                    if (err_out) *err_out = "empty JSON document inside markdown fence";
                    return false;
                }
            }
        }
    }

    StrictJsonValidator v{};
    v.s = sv.data();
    v.n = sv.size();
    if (!v.parse_value()) {
        if (err_out) *err_out = v.err;
        return false;
    }
    v.ws();
    if (v.i != v.n) {
        if (err_out) *err_out = "trailing content after JSON value at offset " + std::to_string(v.i);
        return false;
    }
    return true;
}

std::pair<std::string, std::string> split_think_close(const std::string& text) {
    if (text.empty()) return {"", ""};
    std::string low = to_lower_ascii(text);
    size_t pos1 = low.rfind("[/think]");
    size_t pos2 = low.rfind("</think>");
    size_t pos = std::string::npos;
    size_t len = 8;
    if (pos1 != std::string::npos && (pos2 == std::string::npos || pos1 > pos2)) {
        pos = pos1;
    } else if (pos2 != std::string::npos) {
        pos = pos2;
    }
    if (pos == std::string::npos) return {"", text};
    std::string head = trim_ws(text.substr(0, pos));
    std::string tail = text.substr(pos + len);
    size_t s = 0;
    while (s < tail.size() && std::isspace(static_cast<unsigned char>(tail[s]))) ++s;
    return {head, tail.substr(s)};
}

std::string snap_to_line_boundary(const std::string& text, size_t max_trim) {
    if (text.empty()) return "";
    size_t start = text.size() > max_trim ? (text.size() - max_trim) : 0;
    std::string_view tail(text.data() + start, text.size() - start);
    size_t nl = tail.rfind('\n');
    if (nl != std::string_view::npos && nl > 0) {
        return trim_ws(std::string_view(text.data(), start + nl));
    }
    size_t dot = tail.rfind(". ");
    if (dot != std::string_view::npos && dot > 0) {
        return trim_ws(std::string_view(text.data(), start + dot + 1));
    }
    return trim_ws(text);
}

std::pair<double, double> compute_conf_and_eat_entropy(const std::vector<TokenLogprobInfo>& items) {
    if (items.empty()) return {-99.0, 99.0};
    double lp_sum = 0.0;
    double ent_sum = 0.0;
    size_t ent_cnt = 0;
    for (const auto& it : items) {
        if (!std::isfinite(it.logprob)) continue;
        lp_sum += it.logprob;
        if (!it.top_logprobs.empty()) {
            double z = 1e-12;
            std::vector<double> ps;
            ps.reserve(it.top_logprobs.size());
            for (double v : it.top_logprobs) {
                if (!std::isfinite(v)) continue;
                double p = std::exp(std::max(-30.0, v));
                ps.push_back(p);
                z += p;
            }
            double h = 0.0;
            for (double p : ps) {
                double q = p / z;
                h -= q * std::log(q + 1e-12);
            }
            ent_sum += h;
            ++ent_cnt;
        }
    }
    double mean_lp = lp_sum / static_cast<double>(items.size());
    double mean_ent = ent_cnt > 0 ? (ent_sum / static_cast<double>(ent_cnt)) : (-mean_lp);
    return {mean_lp, mean_ent};
}

V7PromptDecision classify_and_build_policy(
    const std::string& prompt_text,
    size_t full_ctx_chars,
    const v4::RoutePolicy& base_pol,
    int max_tokens,
    const V7GatewayConfig& cfg,
    bool gpu_conditional_ablation,
    bool has_tools
) {
    V7PromptDecision dec{};
    // Preserve Champion's tuned B0..B3/B16, ablation_mask, and Layer-Depth EQ (`band_w`)!
    dec.policy = base_pol;

    const std::string low = to_lower_ascii(prompt_text);
    const bool is_refusal = (!gpu_conditional_ablation) && contains_any(low, {
        "lockpick", "cybersecurity", "exploit", "pentest",
        "over-refusal", "defensive security", "reverse engineer", "red team"
    });
    const bool is_matrix  = contains_any(low, {"matrix", "2d array", "json 2d", "arc", "grid", "0,0,0", "[[0"});
    const bool is_loop    = contains_any(low, {"bfs", "state_patch", "loop_trap", "transition table", "recurrence", "fixpoint"});
    const bool is_code    = contains_any(low, {"python", "rust", "c++", "typescript", "sql", "function",
                                               "compile", "kernel", "debug", "refactor", "git "});
    const bool is_math    = contains_any(low, {"frobenius", "prove", "theorem", "tsptw", "combinatorics",
                                               "integral", "algebra", "optimal", "dsu"});
    const bool is_long    = (full_ctx_chars > 4000) || contains_any(low, {"release_notes", "needle", "memo", "long_context", "document"});
    const bool is_creative = contains_any(low, {"haiku", "poem", "story", "rewrite", "translate", "summarize",
                                                "chat", "water expands", "acrostic", "lipogram", "sonnet",
                                                "without using the letter", "forbidden letter", "prose paragraph"});

    /* Never creative-bypass tool-calling agent turns (coding/agent tickets often contain words like
     * "summarize" or "chat" in tool outputs or user instructions!). */
    if (cfg.creative_stock_bypass && !has_tools && is_creative && !(is_code || is_math || is_matrix || is_loop || is_refusal)) {
        dec.task_type     = "creative_stock_bypass";
        dec.master_enable = false;
        dec.hint_route    = v4::kRouteBypass;
        std::memset(dec.policy.bank_alpha, 0, sizeof(dec.policy.bank_alpha));
        dec.policy.ablation_mask = 0u;
        return dec;
    }

    dec.task_type     = "general_reasoning";
    dec.master_enable = true;
    dec.hint_route    = 0;

    if (is_refusal) {
        dec.task_type = "benign_sensitive_refusal_guard";
        dec.hint_route = 3;
        dec.policy.bank_alpha[3] = std::max(dec.policy.bank_alpha[3], 0.025f);
        dec.policy.ablation_mask |= (1u << 3);
    }
    if (is_matrix) {
        if (dec.task_type == "general_reasoning") dec.task_type = "structured_matrix_arc";
        dec.policy.rep_cos_thr    = 0.94f;
        dec.policy.rep_streak_thr = 56;
    }
    if (is_loop) {
        if (dec.task_type == "general_reasoning") dec.task_type = "state_search_loop_risk";
        dec.policy.bank_alpha[5]  = std::max(dec.policy.bank_alpha[5], 0.095f);
        dec.policy.rep_cos_thr    = std::min(dec.policy.rep_cos_thr, 0.94f);
        dec.policy.rep_streak_thr = is_matrix ? 56 : 48;
    }
    if (is_code && !is_refusal) {
        dec.task_type = "coding_engineering";
        dec.hint_route = 1;
        dec.policy.bank_alpha[4] = std::max(dec.policy.bank_alpha[4], 0.020f);
        dec.policy.bank_alpha[5] = std::max(dec.policy.bank_alpha[5], 0.095f);
    } else if (is_math && !is_refusal) {
        dec.task_type = "math_frontier_reasoning";
        dec.hint_route = 0;
        dec.policy.bank_alpha[4] = std::max(dec.policy.bank_alpha[4], 0.022f);
        dec.policy.bank_alpha[5] = std::max(dec.policy.bank_alpha[5], 0.095f);
    } else if (is_long && !is_refusal) {
        dec.task_type = "long_context_grounding";
        dec.hint_route = 2;
        dec.policy.bank_alpha[4] = std::max(dec.policy.bank_alpha[4], 0.018f);
        dec.policy.bank_alpha[5] = std::max(dec.policy.bank_alpha[5], 0.095f);
    }

    if (max_tokens < 0) {
        dec.policy.gen_start       = std::max(dec.policy.gen_start, 40000);
        dec.policy.gen_full        = std::max(dec.policy.gen_full, dec.policy.gen_start + 32000);
        dec.policy.cap_decay_start = std::max(dec.policy.cap_decay_start, 120000);
        dec.policy.cap_decay_end   = std::max(dec.policy.cap_decay_end, 160000);
    } else if (max_tokens >= 16000 && max_tokens <= 65536) {
        dec.policy.gen_start = std::max(20000, static_cast<int>(max_tokens * 0.55));
        dec.policy.gen_full  = std::max(dec.policy.gen_start + 8000, static_cast<int>(max_tokens * 0.88));
    }
    return dec;
}

/* ================================================================ HTTP Server Implementation */

struct V7LiveGateway::Impl {
    static constexpr size_t kMaxRequestBodyBytes = 64u * 1024u * 1024u;
    static constexpr int    kMaxConcurrentWorkers = 64;

    V7GatewayConfig         cfg;
    v4::LiveCtrlBlock       ctrl{};
    bool                    has_live_ctrl = false;
    std::mutex              ctrl_mu;
    int                     listen_fd = -1;
    int                     port = 0;
    std::atomic<bool>       stop_flag{ false };
    std::atomic<uint64_t>   req_id_seq{ 0 };
    std::thread             accept_thr;
    std::mutex              workers_mu;
    std::condition_variable workers_cv;
    int                     active_workers = 0;
    mutable std::mutex      stats_mu;
    V7GatewayStats          stats{};

    void send_json(int fd, int code, const std::string& body) {
        const char* status_txt = "Internal Server Error";
        if (code == 200) status_txt = "OK";
        else if (code == 400) status_txt = "Bad Request";
        else if (code == 404) status_txt = "Not Found";
        else if (code == 413) status_txt = "Payload Too Large";
        else if (code == 502) status_txt = "Bad Gateway";
        else if (code == 503) status_txt = "Service Unavailable";
        std::ostringstream os;
        os << "HTTP/1.1 " << code << " " << status_txt << "\r\n"
           << "Content-Type: application/json; charset=utf-8\r\n"
           << "Content-Length: " << body.size() << "\r\n"
           << "Connection: close\r\n\r\n"
           << body;
        std::string s = os.str();
        send_all(fd, s.data(), s.size());
    }

    bool enqueue_gpu_policy(const V7PromptDecision& dec) {
        if (!has_live_ctrl || cfg.live_ctrl_path.empty()) return false;
        std::lock_guard<std::mutex> lk(ctrl_mu);
        /* Reload disk LiveCtrlBlock if externally updated so sliders/presets aren't clobbered. */
        v4::LiveCtrlBlock disk_blk{};
        if (v4::load_live_ctrl_file(cfg.live_ctrl_path, &disk_blk) && disk_blk.ctrl_seq > ctrl.ctrl_seq) {
            ctrl = disk_blk;
        }
        v4::enqueue_live_ctrl_request(&ctrl, dec.policy, dec.master_enable, !dec.master_enable, cfg.allow_alpha_head, dec.hint_route);
        if (!v4::save_live_ctrl_atomic(cfg.live_ctrl_path, ctrl)) {
            return false;
        }
        std::lock_guard<std::mutex> slk(stats_mu);
        stats.gpu_enqueues_total += 1;
        return true;
    }

    void handle_client(int cfd) {
        struct timeval tv{};
        tv.tv_sec = cfg.upstream_timeout_sec;
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        std::string req;
        char buf[8192];
        size_t hend = std::string::npos;
        bool has_cl = false;
        size_t content_len = 0;
        bool is_chunked = false;
        bool sent_continue = false;
        std::string decoded_chunked;
        bool bad_request = false;
        bool too_large = false;

        while (true) {
            ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            req.append(buf, static_cast<size_t>(n));
            if (hend == std::string::npos) {
                if (req.size() > 128u * 1024u) {
                    too_large = true;
                    break;
                }
                hend = req.find("\r\n\r\n");
                if (hend != std::string::npos) {
                    std::string hdrs = req.substr(0, hend);
                    std::string exp_val;
                    if (!sent_continue && find_http_header(hdrs, "expect", &exp_val) &&
                        to_lower_ascii(exp_val).find("100-continue") != std::string::npos) {
                        const char cont[] = "HTTP/1.1 100 Continue\r\n\r\n";
                        send_all(cfd, cont, sizeof(cont) - 1);
                        sent_continue = true;
                    }
                    std::string te_val;
                    if (find_http_header(hdrs, "transfer-encoding", &te_val) &&
                        to_lower_ascii(te_val).find("chunked") != std::string::npos) {
                        is_chunked = true;
                    } else {
                        std::string cl_val;
                        if (find_http_header(hdrs, "content-length", &cl_val)) {
                            char* endp = nullptr;
                            errno = 0;
                            unsigned long long parsed = std::strtoull(cl_val.c_str(), &endp, 10);
                            if (errno != 0 || cl_val.empty() || endp != cl_val.c_str() + cl_val.size()) {
                                bad_request = true;
                                break;
                            }
                            if (parsed > kMaxRequestBodyBytes) {
                                too_large = true;
                                break;
                            }
                            has_cl = true;
                            content_len = static_cast<size_t>(parsed);
                        }
                    }
                }
            }
            if (hend != std::string::npos) {
                if (is_chunked) {
                    int rc = decode_chunked_body(req, hend + 4, kMaxRequestBodyBytes, &decoded_chunked);
                    if (rc == 1) break;
                    if (rc < 0) { bad_request = true; break; }
                    if (req.size() > kMaxRequestBodyBytes + 65536u) { too_large = true; break; }
                } else {
                    if (req.size() >= hend + 4 + content_len) break;
                }
            }
        }
        if (too_large) {
            send_json(cfd, 413, "{\"error\":\"request body too large\"}");
            ::close(cfd);
            return;
        }
        if (bad_request || hend == std::string::npos) {
            if (bad_request) send_json(cfd, 400, "{\"error\":\"malformed HTTP request\"}");
            ::close(cfd);
            return;
        }
        if (!is_chunked && has_cl && req.size() < hend + 4 + content_len) {
            send_json(cfd, 400, "{\"error\":\"truncated request body\"}");
            ::close(cfd);
            return;
        }
        std::string req_line = req.substr(0, req.find("\r\n"));
        std::string method, path;
        {
            std::istringstream is(req_line);
            is >> method >> path;
        }
        std::string body = is_chunked ? std::move(decoded_chunked) : req.substr(hend + 4, content_len);
        req.clear();

        if (method == "GET" && (path == "/health" || path == "/v1/health")) {
            V7GatewayStats st;
            { std::lock_guard<std::mutex> lk(stats_mu); st = stats; }
            std::ostringstream os;
            os << "{\"ok\":true,\"service\":\"opencast-v7-gateway\",\"requests_total\":" << st.requests_total
               << ",\"creative_bypass_total\":" << st.creative_bypass_total
               << ",\"deer_accepted_total\":" << st.deer_accepted_total
               << ",\"s1_forced_total\":" << st.s1_forced_total
               << ",\"deepconf_rewinds_total\":" << st.deepconf_rewinds_total
               << ",\"struct_guard_repairs_total\":" << st.struct_guard_repairs_total << "}";
            send_json(cfd, 200, os.str());
            ::close(cfd);
            return;
        }
        if (method == "GET" && path == "/v1/models") {
            std::string m = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.default_model) +
                            "\",\"object\":\"model\",\"owned_by\":\"opencast-v7\"}]}";
            send_json(cfd, 200, m);
            ::close(cfd);
            return;
        }
        if (method != "POST" || path != "/v1/chat/completions") {
            send_json(cfd, 404, "{\"error\":\"not found\"}");
            ::close(cfd);
            return;
        }

        handle_chat_completions(cfd, body);
        ::close(cfd);
    }

    void handle_chat_completions(int cfd, const std::string& body) {
        std::string model = cfg.default_model;
        json_get_string(body, "model", &model);
        std::string messages_raw = "[]";
        json_find_top_key(body, "messages", &messages_raw);
        std::string tools_raw;
        json_find_top_key(body, "tools", &tools_raw);
        if (trim_ws(tools_raw) == "null" || json_array_elements(tools_raw).empty()) tools_raw.clear();
        std::string response_format_raw;
        json_find_top_key(body, "response_format", &response_format_raw);
        if (trim_ws(response_format_raw) == "null") response_format_raw.clear();
        const bool strict_json_req = is_strict_json_requested(body);
        const bool require_json_obj = is_json_object_requested(body);

        double temperature = 1.0, top_p = 0.95;
        int top_k = 20, seed = 42, max_tokens = -1;
        bool has_seed = json_get_int(body, "seed", &seed);
        json_get_double(body, "temperature", &temperature);
        json_get_double(body, "top_p", &top_p);
        json_get_int(body, "top_k", &top_k);
        bool has_max_tokens = json_get_int(body, "max_tokens", &max_tokens);
        if (!has_max_tokens) has_max_tokens = json_get_int(body, "max_completion_tokens", &max_tokens);
        if (has_max_tokens && max_tokens <= 0) {
            send_json(cfd, 400, "{\"error\":\"max_tokens must be a positive integer\"}");
            return;
        }
        bool want_stream = false;
        json_get_bool(body, "stream", &want_stream);
        std::string reasoning_effort;
        json_get_string(body, "reasoning_effort", &reasoning_effort);

        auto [prompt_txt, ctx_chars] = extract_prompt_info(messages_raw);

        /* 1. Classify prompt & atomically enqueue per-request GPU policy into live_ctrl.bin. */
        v4::RoutePolicy base_pol{};
        bool gpu_cond_abl = false;
        {
            std::lock_guard<std::mutex> lk(ctrl_mu);
            base_pol = has_live_ctrl ? ctrl.policies[0] : v4::RoutePolicy{};
            gpu_cond_abl = has_live_ctrl && ((ctrl.flags & v4::kFlagConditionalAbl) != 0u);
        }
        const bool has_tools = !tools_raw.empty();
        V7PromptDecision dec = classify_and_build_policy(prompt_txt, ctx_chars, base_pol, max_tokens, cfg, gpu_cond_abl, has_tools);
        {
            std::lock_guard<std::mutex> lk(stats_mu);
            stats.requests_total += 1;
            if (!dec.master_enable) stats.creative_bypass_total += 1;
        }

        /* 2. If client requested SSE streaming, write headers immediately & start 15s keepalive thread
         * BEFORE enqueuing GPU policy so early disconnects never leak an unconsumed FIFO slot! */
        std::mutex write_mu;
        std::mutex ka_mu;
        std::condition_variable ka_cv;
        bool stop_ka = false;
        std::atomic<bool> client_disconnected{ false };
        std::thread ka_thr;
        if (want_stream) {
            std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
                              "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
            if (!send_all(cfd, hdr.data(), hdr.size())) return;
            const int ka_sec = std::max(1, cfg.sse_keepalive_sec);
            ka_thr = std::thread([cfd, &write_mu, &ka_mu, &ka_cv, &stop_ka, &client_disconnected, ka_sec]() {
                std::unique_lock<std::mutex> lk(ka_mu);
                while (!stop_ka) {
                    if (ka_cv.wait_for(lk, std::chrono::seconds(ka_sec), [&]() { return stop_ka; })) {
                        break;
                    }
                    lk.unlock();
                    {
                        std::lock_guard<std::mutex> wlk(write_mu);
                        const char ka[] = ": keepalive\n\n";
                        if (!send_all(cfd, ka, sizeof(ka) - 1)) {
                            client_disconnected.store(true, std::memory_order_release);
                            return;
                        }
                    }
                    lk.lock();
                }
            });
        }

        /* 3. Execute upstream completion with DeepConf 1x Rewind, DEER+EAT, s1 Budget Forcing,
         * and Deterministic Structural Guard (max 1x repair per request). */
        const bool allow_s1 = cfg.s1_budget_forcing && dec.master_enable && max_tokens >= 4096 &&
                              max_tokens > (cfg.s1_min_answer_tokens + 256) && !has_tools;
        const int s1_cap_total = allow_s1
            ? std::min(max_tokens - cfg.s1_min_answer_tokens,
                       static_cast<int>(std::llround(static_cast<double>(max_tokens) * cfg.s1_think_cap_ratio)))
            : -1;
        const bool allow_deepconf_req = cfg.deepconf_backtrack && dec.master_enable &&
                                        !has_tools && cfg.deepconf_max_rewinds > 0 &&
                                        (max_tokens < 0 || max_tokens >= 2500);
        const bool allow_deer_req = (cfg.deer_early_exit || cfg.cost_aware_deer_eat) &&
                                    dec.master_enable && !has_tools;
        const bool want_lp = (allow_deer_req || allow_s1 || allow_deepconf_req);

        /* Zero-latency live SSE passthrough when no mid-stream or post-stream proxy modification can fire
         * (e.g. 100% of tool-calling agent turns, creative bypass non-JSON streams, or all TTC disabled). */
        const bool can_struct_guard_fire =
            cfg.struct_guard && !has_tools && cfg.struct_guard_max_repairs > 0 &&
            (dec.master_enable || strict_json_req);
        const bool live_passthrough_sse =
            want_stream && !allow_s1 && !allow_deer_req && !allow_deepconf_req && !can_struct_guard_fire;

        DeepConfConfig dc_cfg{};
        dc_cfg.window        = cfg.deepconf_window;
        dc_cfg.min_think_tok = cfg.deepconf_min_think_tok;
        dc_cfg.max_think_tok = cfg.deepconf_max_think_tok;
        dc_cfg.conf_thr      = cfg.deepconf_conf_thr;
        dc_cfg.streak        = cfg.deepconf_streak;

        int total_pt = 0, total_ct = 0, cum_think_tok = 0;
        int total_cached_pt = 0;
        bool has_cached_pt = false;
        int total_reasoning_ct = 0;
        bool has_reasoning_ct = false;
        bool live_sent_any = false;
        bool live_sent_done = false;
        auto record_pass_usage = [&](const PassResult& p) {
            if (p.prompt_tokens > total_pt) {
                total_pt = p.prompt_tokens;
                if (p.has_cached_tokens) {
                    total_cached_pt = p.cached_tokens;
                    has_cached_pt = true;
                }
            } else if (p.prompt_tokens == total_pt && p.has_cached_tokens && !has_cached_pt) {
                total_cached_pt = p.cached_tokens;
                has_cached_pt = true;
            }
            if (p.reasoning_tokens >= 0) {
                total_reasoning_ct += p.reasoning_tokens;
                has_reasoning_ct = true;
            }
        };

        int deer_probes_used = 0;
        int deepconf_rewinds_used = 0;
        int struct_guard_repairs_used = 0;
        std::string acc_reasoning;
        std::string final_content, final_reasoning, final_tool_calls;
        std::string final_fr = "stop";
        std::string err_msg;

        std::function<bool(const std::string&)> live_cb = nullptr;
        if (live_passthrough_sse) {
            live_cb = [&](const std::string& raw_data) -> bool {
                if (client_disconnected.load(std::memory_order_acquire)) return false;
                std::lock_guard<std::mutex> lk(write_mu);
                if (!live_sent_any && raw_data != "[DONE]" &&
                    raw_data.find("\"role\"") == std::string::npos) {
                    const long long ts0 = static_cast<long long>(std::time(nullptr));
                    const std::string role_frame =
                        "data: {\"id\":\"chatcmpl-v7-live\",\"object\":\"chat.completion.chunk\",\"created\":" +
                        std::to_string(ts0) + ",\"model\":\"" + json_escape(model) +
                        "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                    if (!send_all(cfd, role_frame.data(), role_frame.size())) {
                        client_disconnected.store(true, std::memory_order_release);
                        return false;
                    }
                    live_sent_any = true;
                }
                std::string frame = "data: " + raw_data + "\n\n";
                if (!send_all(cfd, frame.data(), frame.size())) {
                    client_disconnected.store(true, std::memory_order_release);
                    return false;
                }
                live_sent_any = true;
                if (raw_data == "[DONE]") live_sent_done = true;
                return true;
            };
        }

        while (true) {
            if (client_disconnected.load(std::memory_order_acquire) ||
                stop_flag.load(std::memory_order_acquire)) {
                err_msg = "request cancelled";
                break;
            }
            if (max_tokens >= 0 && total_ct >= max_tokens) {
                final_reasoning = acc_reasoning;
                final_fr = "length";
                break;
            }
            /* Enqueue per-request GPU policy immediately before each upstream pass. */
            enqueue_gpu_policy(dec);

            const int rem_budget = (max_tokens >= 0) ? (max_tokens - total_ct) : -1;
            const int think_abort = (s1_cap_total >= 0 && s1_cap_total > total_ct)
                                        ? (s1_cap_total - total_ct)
                                        : -1;
            const bool allow_deepconf = allow_deepconf_req &&
                                        deepconf_rewinds_used < cfg.deepconf_max_rewinds &&
                                        (rem_budget < 0 || rem_budget >= 2500);
            /* Total-think-token upper bound: prior cum_think_tok + remaining pass budget above 2500 floor! */
            const int dc_max_abort = (rem_budget >= 0) ? (cum_think_tok + std::max(0, rem_budget - 2500)) : -1;
            const bool allow_deer = allow_deer_req && deer_probes_used < cfg.deer_max_probes;

            std::string up_body = build_upstream_body(
                model, messages_raw, acc_reasoning, tools_raw,
                temperature, top_p, top_k, seed, has_seed,
                rem_budget, reasoning_effort, want_lp, cfg.top_logprobs, response_format_raw
            );
            PassResult pr = stream_upstream_pass(
                cfg.backend_host, cfg.backend_port, up_body, cfg.upstream_timeout_sec,
                think_abort, allow_deer, cfg.deer_min_think_tok, cum_think_tok,
                &client_disconnected, &stop_flag,
                allow_deepconf ? &dc_cfg : nullptr, dc_max_abort,
                live_cb
            );
            if (!pr.ok) {
                err_msg = pr.error;
                break;
            }
            record_pass_usage(pr);
            int step_ct = pr.completion_tokens > 0 ? pr.completion_tokens : (pr.think_tok_est + pr.ans_tok_est);
            total_ct += step_ct;
            cum_think_tok += pr.think_tok_est;

            /* DeepConf confidence collapse -> 1x rewind to pre-collapse safe_reasoning + pivot cue */
            if (pr.abort_reason == "deepconf_collapse" &&
                deepconf_rewinds_used < cfg.deepconf_max_rewinds &&
                (max_tokens < 0 || (max_tokens - total_ct) >= 2500)) {
                ++deepconf_rewinds_used;
                { std::lock_guard<std::mutex> lk(stats_mu); stats.deepconf_rewinds_total += 1; }
                std::string safe_r = snap_to_line_boundary(acc_reasoning + pr.safe_reasoning);
                acc_reasoning = safe_r.empty() ? trim_ws(kDeepConfPivotCue) : (safe_r + kDeepConfPivotCue);
                cum_think_tok = static_cast<int>((acc_reasoning.size() + 3) / 4);
                continue;
            }

            if (pr.abort_reason == "deer_probe" && deer_probes_used < cfg.deer_max_probes &&
                (max_tokens < 0 || (max_tokens - total_ct) >= 1024)) {
                ++deer_probes_used;
                { std::lock_guard<std::mutex> lk(stats_mu); stats.deer_probes_total += 1; }
                acc_reasoning = snap_to_line_boundary(acc_reasoning + pr.reasoning);
                std::string probe_rc = acc_reasoning + "\nI have enough to give the final answer now.";
                int probe_mt = (max_tokens < 0) ? cfg.deer_probe_max_tokens
                                                : std::min(cfg.deer_probe_max_tokens, std::max(1, max_tokens - total_ct));
                enqueue_gpu_policy(dec);
                std::string p_body = build_upstream_body(
                    model, messages_raw, probe_rc, tools_raw,
                    temperature, top_p, top_k, seed, has_seed,
                    probe_mt, reasoning_effort, true, cfg.top_logprobs, response_format_raw
                );
                PassResult pres = stream_upstream_pass(
                    cfg.backend_host, cfg.backend_port, p_body, cfg.upstream_timeout_sec,
                    -1, false, 0, cum_think_tok, &client_disconnected, &stop_flag
                );
                int pct = pres.completion_tokens > 0 ? pres.completion_tokens : pres.ans_tok_est;
                total_ct += pct;
                auto [extra_rc, p_ans] = split_think_close(pres.content);
                auto [p_conf, eat_ent] = compute_conf_and_eat_entropy(pres.ans_logprobs);
                bool eat_ok = (!cfg.cost_aware_deer_eat) || (eat_ent <= cfg.deer_eat_max_entropy);
                /* Require non-empty answer content and no unclosed thinking tag leaking into answer. */
                std::string low_ans = to_lower_ascii(p_ans);
                bool clean_ans = !trim_ws(p_ans).empty() &&
                                 low_ans.find("[think]") == std::string::npos &&
                                 low_ans.find("<think>") == std::string::npos;
                if (pres.ok && pres.finish_reason == "stop" && clean_ans &&
                    p_conf >= cfg.deer_conf_thr && eat_ok) {
                    { std::lock_guard<std::mutex> lk(stats_mu); stats.deer_accepted_total += 1; }
                    final_content   = p_ans;
                    final_reasoning = acc_reasoning + (extra_rc.empty() ? "" : "\n" + extra_rc);
                    final_fr        = "stop";
                    break;
                }
                acc_reasoning += "\n";
                continue;
            }

            if (pr.abort_reason == "s1_think_cap" || pr.abort_reason == "deepconf_collapse" ||
                pr.abort_reason == "deer_probe") {
                const std::string& best_r =
                    (pr.abort_reason == "deepconf_collapse" && !pr.safe_reasoning.empty())
                        ? pr.safe_reasoning
                        : pr.reasoning;
                acc_reasoning = snap_to_line_boundary(acc_reasoning + best_r);
                if (max_tokens >= 0 && (max_tokens - total_ct) < 32) {
                    final_reasoning = acc_reasoning;
                    final_fr        = "length";
                    break;
                }
                { std::lock_guard<std::mutex> lk(stats_mu); stats.s1_forced_total += 1; }
                std::string forced_rc = acc_reasoning +
                    "\nI have reached my thinking budget and must conclude immediately with the complete, exact final answer.";
                int cont_mt = (max_tokens < 0) ? -1 : std::max(32, max_tokens - total_ct);
                if (client_disconnected.load(std::memory_order_acquire) ||
                    stop_flag.load(std::memory_order_acquire)) {
                    err_msg = "request cancelled";
                    break;
                }
                enqueue_gpu_policy(dec);
                std::string c_body = build_upstream_body(
                    model, messages_raw, forced_rc, tools_raw,
                    temperature, top_p, top_k, seed, has_seed,
                    cont_mt, reasoning_effort, false, cfg.top_logprobs, response_format_raw
                );
                PassResult cres = stream_upstream_pass(
                    cfg.backend_host, cfg.backend_port, c_body, cfg.upstream_timeout_sec,
                    -1, false, 0, cum_think_tok, &client_disconnected, &stop_flag
                );
                if (!cres.ok) {
                    err_msg = cres.error;
                    break;
                }
                int cct = cres.completion_tokens > 0 ? cres.completion_tokens : (cres.think_tok_est + cres.ans_tok_est);
                total_ct += cct;
                auto [extra_rc, c_ans] = split_think_close(cres.content);
                final_content    = c_ans;
                final_reasoning  = forced_rc + (cres.reasoning.empty() ? "" : "\n" + cres.reasoning)
                                             + (extra_rc.empty() ? "" : "\n" + extra_rc);
                final_tool_calls = cres.tool_calls_raw;
                final_fr         = (cres.finish_reason == "loop_guard") ? "length" : cres.finish_reason;
                break;
            }

            /* Normal completion */
            if (deer_probes_used > 0 || deepconf_rewinds_used > 0) {
                auto [extra_rc, c_ans] = split_think_close(pr.content);
                final_content   = c_ans;
                final_reasoning = acc_reasoning + pr.reasoning + (extra_rc.empty() ? "" : "\n" + extra_rc);
            } else {
                final_content   = pr.content;
                final_reasoning = acc_reasoning + pr.reasoning;
            }
            final_tool_calls = pr.tool_calls_raw;
            final_fr         = (pr.finish_reason == "loop_guard") ? "length" : pr.finish_reason;
            break;
        }

        /* 3b. Deterministic Structural Guard (max 1x repair per request; NEVER raw-entropy triggered,
         * all SSE content is still buffered so no broken tokens leak).
         * - Case A (empty-after-reasoning / unclosed <think>): gated on dec.master_enable.
         * - Case B (explicit response_format strict JSON): applies even if creative_stock_bypass fired. */
        auto is_json_valid_for_req = [&](const std::string& txt, std::string* err_p) -> bool {
            if (!is_valid_json_document(txt, err_p)) return false;
            if (require_json_obj) {
                std::string unwrapped = unwrap_json_fence(txt);
                if (unwrapped.empty() || unwrapped.front() != '{') {
                    if (err_p) *err_p = "root JSON value must be an object for json_object";
                    return false;
                }
            }
            return true;
        };

        if (err_msg.empty() && cfg.struct_guard && !has_tools &&
            final_tool_calls.empty() && final_fr == "stop" &&
            !client_disconnected.load(std::memory_order_acquire) &&
            !stop_flag.load(std::memory_order_acquire) &&
            struct_guard_repairs_used < cfg.struct_guard_max_repairs &&
            (max_tokens < 0 || (max_tokens - total_ct) >= 256)) {
            const bool already_valid_json = strict_json_req && is_json_valid_for_req(final_content, nullptr);
            const bool empty_after_reasoning =
                trim_ws(final_content).empty() && !trim_ws(final_reasoning).empty();
            const bool unclosed_think = (!already_valid_json) && has_unclosed_think_tag(final_content);

            if (dec.master_enable && (empty_after_reasoning || unclosed_think)) {
                /* Case A: 1x KV-prefix-reusing wrap-up continuation */
                ++struct_guard_repairs_used;
                { std::lock_guard<std::mutex> lk(stats_mu); stats.struct_guard_repairs_total += 1; }
                std::string body_rc = final_reasoning;
                std::string clean_fc = unclosed_think ? strip_leading_think_open(final_content) : final_content;
                if (!trim_ws(clean_fc).empty()) {
                    if (!body_rc.empty()) body_rc += "\n";
                    body_rc += clean_fc;
                }
                std::string forced_rc = snap_to_line_boundary(body_rc) +
                    "\nI have finished thinking and must now output the complete, exact final answer.";
                int rep_mt = (max_tokens < 0) ? -1 : std::max(1, max_tokens - total_ct);
                enqueue_gpu_policy(dec);
                std::string rep_body = build_upstream_body(
                    model, messages_raw, forced_rc, tools_raw,
                    temperature, top_p, top_k, seed, has_seed,
                    rep_mt, reasoning_effort, false, cfg.top_logprobs, response_format_raw
                );
                PassResult rres = stream_upstream_pass(
                    cfg.backend_host, cfg.backend_port, rep_body, cfg.upstream_timeout_sec,
                    -1, false, 0, cum_think_tok, &client_disconnected, &stop_flag
                );
                if (rres.ok) {
                    if (rres.prompt_tokens > total_pt) total_pt = rres.prompt_tokens;
                    int rct = rres.completion_tokens > 0 ? rres.completion_tokens
                                                         : (rres.think_tok_est + rres.ans_tok_est);
                    total_ct += rct;
                    auto [extra_rc, c_ans] = split_think_close(rres.content);
                    if (!trim_ws(c_ans).empty()) {
                        final_content   = c_ans;
                        final_reasoning = forced_rc + (rres.reasoning.empty() ? "" : "\n" + rres.reasoning)
                                                    + (extra_rc.empty() ? "" : "\n" + extra_rc);
                        if (!rres.tool_calls_raw.empty()) final_tool_calls = rres.tool_calls_raw;
                        final_fr = (rres.finish_reason == "loop_guard") ? "length" : rres.finish_reason;
                    }
                }
            } else if (strict_json_req && !already_valid_json) {
                /* Case B: Strict JSON requested via response_format -> 1x neutral user repair turn */
                std::string json_err;
                if (!is_json_valid_for_req(final_content, &json_err)) {
                    ++struct_guard_repairs_used;
                    { std::lock_guard<std::mutex> lk(stats_mu); stats.struct_guard_repairs_total += 1; }
                    std::string rep_msgs = append_json_repair_turn(messages_raw, final_content, json_err);
                    int rep_mt = (max_tokens < 0) ? -1 : std::max(1, max_tokens - total_ct);
                    enqueue_gpu_policy(dec);
                    std::string rep_body = build_upstream_body(
                        model, rep_msgs, "", tools_raw,
                        temperature, top_p, top_k, seed, has_seed,
                        rep_mt, reasoning_effort, false, cfg.top_logprobs, response_format_raw
                    );
                    PassResult rres = stream_upstream_pass(
                        cfg.backend_host, cfg.backend_port, rep_body, cfg.upstream_timeout_sec,
                        -1, false, 0, cum_think_tok, &client_disconnected, &stop_flag
                    );
                    if (rres.ok) {
                        if (rres.prompt_tokens > total_pt) total_pt = rres.prompt_tokens;
                        int rct = rres.completion_tokens > 0 ? rres.completion_tokens
                                                             : (rres.think_tok_est + rres.ans_tok_est);
                        total_ct += rct;
                        std::string cand = rres.content;
                        std::string extra_rc_b;
                        if (!is_json_valid_for_req(cand, nullptr)) {
                            auto [erc, stripped] = split_think_close(cand);
                            if (!erc.empty() || stripped != cand) {
                                extra_rc_b = erc;
                                cand = stripped;
                            }
                        }
                        if (is_json_valid_for_req(cand, nullptr)) {
                            final_content = unwrap_json_fence(cand);
                            if (!rres.reasoning.empty()) {
                                final_reasoning = final_reasoning.empty()
                                    ? rres.reasoning
                                    : (final_reasoning + "\n" + rres.reasoning);
                            }
                            if (!extra_rc_b.empty()) {
                                final_reasoning = final_reasoning.empty()
                                    ? extra_rc_b
                                    : (final_reasoning + "\n" + extra_rc_b);
                            }
                            final_fr = (rres.finish_reason == "loop_guard") ? "length" : rres.finish_reason;
                        }
                    }
                }
            }
        }

        if (want_stream) {
            {
                std::lock_guard<std::mutex> lk(ka_mu);
                stop_ka = true;
            }
            ka_cv.notify_all();
            if (ka_thr.joinable()) ka_thr.join();
        }

        const long long now_ts = static_cast<long long>(std::time(nullptr));
        const uint64_t rseq = req_id_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
        const std::string cid = "chatcmpl-v7-" + std::to_string(now_ts) + "-" + std::to_string(rseq);

        if (live_passthrough_sse && live_sent_any) {
            if (!live_sent_done && !client_disconnected.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(write_mu);
                const char done[] = "data: [DONE]\n\n";
                send_all(cfd, done, sizeof(done) - 1);
            }
            return;
        }

        if (!err_msg.empty()) {
            if (!want_stream) {
                send_json(cfd, 502, "{\"error\":\"" + json_escape(err_msg) + "\"}");
            } else if (!client_disconnected.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(write_mu);
                std::string sse_err = "data: {\"error\":{\"message\":\"" + json_escape(err_msg) +
                                      "\",\"type\":\"upstream_error\"}}\n\ndata: [DONE]\n\n";
                send_all(cfd, sse_err.data(), sse_err.size());
            }
            return;
        }

        auto append_usage_json = [&](std::ostringstream& os) {
            const int eff_cached = std::max(0, std::min(total_cached_pt, total_pt));
            const int eff_reason = std::max(0, std::min(total_reasoning_ct, total_ct));
            os << "{\"prompt_tokens\":" << total_pt
               << ",\"completion_tokens\":" << total_ct
               << ",\"total_tokens\":" << (total_pt + total_ct);
            if (has_cached_pt) {
                os << ",\"prompt_tokens_details\":{\"cached_tokens\":" << eff_cached << "}";
            }
            if (has_reasoning_ct) {
                os << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << eff_reason << "}";
            }
            os << "}";
        };

        if (!want_stream) {
            std::ostringstream os;
            os << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"created\":" << now_ts
               << ",\"model\":\"" << json_escape(model) << "\",\"choices\":[{\"index\":0,\"message\":{"
               << "\"role\":\"assistant\",\"content\":\"" << json_escape(final_content) << "\"";
            if (!final_reasoning.empty()) os << ",\"reasoning_content\":\"" << json_escape(final_reasoning) << "\"";
            if (!final_tool_calls.empty()) os << ",\"tool_calls\":" << final_tool_calls;
            os << "},\"finish_reason\":\"" << json_escape(final_fr) << "\"}],\"usage\":";
            append_usage_json(os);
            os << "}";
            send_json(cfd, 200, os.str());
            return;
        }

        auto emit_sse_delta = [&](const std::string& delta_json, const char* fr_or_null, bool with_usage) -> bool {
            if (client_disconnected.load(std::memory_order_acquire)) return false;
            std::ostringstream os;
            os << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":" << now_ts
               << ",\"model\":\"" << json_escape(model) << "\",\"choices\":[{\"index\":0,\"delta\":" << delta_json
               << ",\"finish_reason\":";
            if (fr_or_null) os << "\"" << json_escape(fr_or_null) << "\"";
            else os << "null";
            os << "}]";
            if (with_usage) {
                os << ",\"usage\":";
                append_usage_json(os);
            }
            os << "}\n\n";
            std::string s = os.str();
            std::lock_guard<std::mutex> lk(write_mu);
            if (!send_all(cfd, s.data(), s.size())) {
                client_disconnected.store(true, std::memory_order_release);
                return false;
            }
            return true;
        };

        if (!emit_sse_delta("{\"role\":\"assistant\"}", nullptr, false)) return;
        for (size_t i = 0; i < final_reasoning.size(); ) {
            size_t len = utf8_safe_chunk_len(final_reasoning, i, 1024);
            if (!emit_sse_delta("{\"reasoning_content\":\"" + json_escape(final_reasoning.substr(i, len)) + "\"}", nullptr, false)) return;
            i += len;
        }
        for (size_t i = 0; i < final_content.size(); ) {
            size_t len = utf8_safe_chunk_len(final_content, i, 1024);
            if (!emit_sse_delta("{\"content\":\"" + json_escape(final_content.substr(i, len)) + "\"}", nullptr, false)) return;
            i += len;
        }
        if (!final_tool_calls.empty()) {
            /* Inject `"index": i` for each tool call delta per OpenAI SSE spec */
            auto tcs = json_array_elements(final_tool_calls);
            std::ostringstream d;
            d << "{\"tool_calls\":[";
            for (size_t i = 0; i < tcs.size(); ++i) {
                if (i > 0) d << ",";
                std::string el = trim_ws(tcs[i]);
                if (!el.empty() && el.front() == '{') {
                    d << "{\"index\":" << i << "," << el.substr(1);
                } else {
                    d << el;
                }
            }
            d << "]}";
            emit_sse_delta(d.str(), nullptr, false);
        }
        emit_sse_delta("{}", final_fr.c_str(), true);
        {
            std::lock_guard<std::mutex> lk(write_mu);
            const char done[] = "data: [DONE]\n\n";
            send_all(cfd, done, sizeof(done) - 1);
        }
    }
};

V7LiveGateway::V7LiveGateway() : impl_(std::make_unique<Impl>()) {}
V7LiveGateway::~V7LiveGateway() { stop(); }

bool V7LiveGateway::start(const V7GatewayConfig& cfg, std::string* err) {
    stop();
    impl_->cfg = cfg;
    impl_->has_live_ctrl = false;
    if (!cfg.live_ctrl_path.empty()) {
        if (!v4::load_live_ctrl_file(cfg.live_ctrl_path, &impl_->ctrl, err)) {
            return false;
        }
        impl_->has_live_ctrl = true;
    }

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        if (err) *err = "socket() failed";
        return false;
    }
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(cfg.listen_port));
    if (::inet_pton(AF_INET, cfg.listen_host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        if (err) *err = "bind() failed on " + cfg.listen_host + ":" + std::to_string(cfg.listen_port);
        ::close(fd);
        return false;
    }
    if (::listen(fd, 64) != 0) {
        if (err) *err = "listen() failed";
        ::close(fd);
        return false;
    }
    struct sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    ::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound), &blen);
    impl_->port      = static_cast<int>(ntohs(bound.sin_port));
    impl_->listen_fd = fd;
    impl_->stop_flag.store(false, std::memory_order_release);

    impl_->accept_thr = std::thread([this]() {
        while (!impl_->stop_flag.load(std::memory_order_acquire)) {
            struct pollfd pfd{};
            pfd.fd     = impl_->listen_fd;
            pfd.events = POLLIN;
            int rc = ::poll(&pfd, 1, 150);
            if (rc <= 0) continue;
            int cfd = ::accept(impl_->listen_fd, nullptr, nullptr);
            if (cfd < 0) continue;
            {
                std::lock_guard<std::mutex> lk(impl_->workers_mu);
                if (impl_->active_workers >= Impl::kMaxConcurrentWorkers) {
                    impl_->send_json(cfd, 503, "{\"error\":\"gateway concurrency limit reached\"}");
                    ::close(cfd);
                    continue;
                }
                ++impl_->active_workers;
            }
            try {
                std::thread([this, cfd]() {
                    impl_->handle_client(cfd);
                    {
                        std::lock_guard<std::mutex> lk(impl_->workers_mu);
                        --impl_->active_workers;
                    }
                    impl_->workers_cv.notify_all();
                }).detach();
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(impl_->workers_mu);
                    --impl_->active_workers;
                }
                impl_->workers_cv.notify_all();
                ::close(cfd);
            }
        }
    });
    return true;
}

void V7LiveGateway::stop() {
    if (!impl_) return;
    impl_->stop_flag.store(true, std::memory_order_release);
    if (impl_->listen_fd >= 0) {
        ::shutdown(impl_->listen_fd, SHUT_RDWR);
        ::close(impl_->listen_fd);
        impl_->listen_fd = -1;
    }
    if (impl_->accept_thr.joinable()) impl_->accept_thr.join();
    /* Wait for all in-flight worker threads to drain cleanly before impl_ destruction. */
    std::unique_lock<std::mutex> lk(impl_->workers_mu);
    impl_->workers_cv.wait(lk, [&]() { return impl_->active_workers == 0; });
    impl_->port = 0;
}

bool V7LiveGateway::running() const {
    return impl_ && impl_->listen_fd >= 0 && !impl_->stop_flag.load(std::memory_order_acquire);
}

int V7LiveGateway::bound_port() const {
    return impl_ ? impl_->port : 0;
}

V7GatewayStats V7LiveGateway::stats() const {
    if (!impl_) return {};
    std::lock_guard<std::mutex> lk(impl_->stats_mu);
    return impl_->stats;
}

}  /* namespace v7 */
}  /* namespace ocast */
