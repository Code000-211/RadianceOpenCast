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
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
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
#include <sys/file.h>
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

/* Return a byte offset <= pos that never lands inside a multi-byte UTF-8 sequence. */
size_t utf8_snap_back(const std::string& s, size_t pos) {
    if (pos >= s.size()) return s.size();
    while (pos > 0 && (static_cast<unsigned char>(s[pos]) & 0xC0u) == 0x80u) {
        --pos;
    }
    return pos;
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

/* Strictly parse unsigned decimal (base 10) or hex (base 16) integer.
 * Rejects empty strings, signs (+/-), 0x prefix, whitespace, trailing chars, and overflow. */
bool parse_strict_uint64(std::string_view sv, int base, unsigned long long* out) {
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

void append_utf8_codepoint(std::string* out, uint32_t cp) {
    if (cp > 0x10FFFFu) cp = 0xFFFDu;
    if (cp < 0x80u) {
        out->push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out->push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool parse_hex4_strict(const std::string& s, size_t pos, uint32_t* out) {
    if (pos + 4 > s.size()) return false;
    uint32_t code = 0;
    for (int k = 0; k < 4; ++k) {
        char h = s[pos + k];
        code <<= 4;
        if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
        else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + h - 'a');
        else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + h - 'A');
        else return false;
    }
    *out = code;
    return true;
}

/* RAII flock() guard on `<live_ctrl_path>.lock` shared with Python studio/protocol.py. */
struct LiveCtrlFlock {
    int fd = -1;
    explicit LiveCtrlFlock(const std::string& ctrl_path, bool exclusive = true) {
        if (ctrl_path.empty()) return;
        const std::string lock_path = ctrl_path + ".lock";
        fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0666);
        if (fd < 0) return;
        const int op = exclusive ? LOCK_EX : LOCK_SH;
        while (::flock(fd, op) != 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            fd = -1;
            break;
        }
    }
    bool locked() const { return fd >= 0; }
    ~LiveCtrlFlock() {
        if (fd >= 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
        }
    }
    LiveCtrlFlock(const LiveCtrlFlock&) = delete;
    LiveCtrlFlock& operator=(const LiveCtrlFlock&) = delete;
};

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

/* Incremental O(N) HTTP/1.1 chunked request body decoder. */
struct IncrementalChunkDecoder {
    enum class State { SizeLine, Data, DataCrlf, Trailers, Done, Error };

    State       state = State::SizeLine;
    size_t      chunk_rem = 0;
    size_t      trailer_bytes = 0;
    std::string line_buf;
    std::string body;

    static constexpr size_t kMaxLineBytes = 4096;
    static constexpr size_t kMaxTrailerBytes = 16384;

    /* Feed newly received bytes. Returns: 1 = complete, 0 = need more, -1 = error, -2 = too large. */
    int feed(std::string_view data, size_t max_body_bytes) {
        size_t pos = 0;
        while (pos < data.size()) {
            if (state == State::Done) return 1;
            if (state == State::Error) return -1;
            if (state == State::SizeLine) {
                size_t nl = data.find('\n', pos);
                if (nl == std::string_view::npos) {
                    line_buf.append(data.data() + pos, data.size() - pos);
                    if (line_buf.size() > kMaxLineBytes) { state = State::Error; return -1; }
                    return 0;
                }
                line_buf.append(data.data() + pos, nl - pos + 1);
                pos = nl + 1;
                if (line_buf.size() > kMaxLineBytes) { state = State::Error; return -1; }
                if (line_buf.size() < 2 || line_buf[line_buf.size() - 2] != '\r') {
                    state = State::Error;
                    return -1;
                }
                std::string hex_s = trim_ws(std::string_view(line_buf.data(), line_buf.size() - 2));
                line_buf.clear();
                size_t semi = hex_s.find(';');
                if (semi != std::string::npos) hex_s = trim_ws(std::string_view(hex_s.data(), semi));
                unsigned long long sz = 0;
                if (!parse_strict_uint64(hex_s, 16, &sz)) { state = State::Error; return -1; }
                if (sz == 0) {
                    state = State::Trailers;
                    trailer_bytes = 0;
                    continue;
                }
                if (sz > max_body_bytes || body.size() > max_body_bytes - static_cast<size_t>(sz)) {
                    state = State::Error;
                    return -2;
                }
                chunk_rem = static_cast<size_t>(sz);
                state = State::Data;
            } else if (state == State::Data) {
                size_t take = std::min(chunk_rem, data.size() - pos);
                body.append(data.data() + pos, take);
                pos += take;
                chunk_rem -= take;
                if (chunk_rem == 0) {
                    line_buf.clear();
                    state = State::DataCrlf;
                }
            } else if (state == State::DataCrlf) {
                while (pos < data.size() && line_buf.size() < 2) {
                    line_buf.push_back(data[pos++]);
                }
                if (line_buf.size() < 2) return 0;
                if (line_buf[0] != '\r' || line_buf[1] != '\n') {
                    state = State::Error;
                    return -1;
                }
                line_buf.clear();
                state = State::SizeLine;
            } else if (state == State::Trailers) {
                size_t nl = data.find('\n', pos);
                if (nl == std::string_view::npos) {
                    size_t add = data.size() - pos;
                    trailer_bytes += add;
                    line_buf.append(data.data() + pos, add);
                    if (trailer_bytes > kMaxTrailerBytes || line_buf.size() > kMaxLineBytes) {
                        state = State::Error;
                        return -1;
                    }
                    return 0;
                }
                size_t add = nl - pos + 1;
                trailer_bytes += add;
                line_buf.append(data.data() + pos, add);
                pos = nl + 1;
                if (trailer_bytes > kMaxTrailerBytes || line_buf.size() > kMaxLineBytes) {
                    state = State::Error;
                    return -1;
                }
                if (line_buf.size() < 2 || line_buf[line_buf.size() - 2] != '\r') {
                    state = State::Error;
                    return -1;
                }
                if (line_buf.size() == 2) {
                    line_buf.clear();
                    state = State::Done;
                    return 1;
                }
                line_buf.clear();
            }
        }
        return (state == State::Done) ? 1 : 0;
    }
};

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
                case 'u': {
                    uint32_t code = 0;
                    if (!parse_hex4_strict(s, i, &code)) return false;
                    i += 4;
                    if (code >= 0xD800u && code <= 0xDBFFu) {
                        if (i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            uint32_t lo = 0;
                            if (parse_hex4_strict(s, i + 2, &lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                i += 6;
                                code = 0x10000u + (((code - 0xD800u) << 10) | (lo - 0xDC00u));
                            } else {
                                /* Lone high surrogate followed by non-low \uXXXX: emit replacement, do not eat next escape. */
                                code = 0xFFFDu;
                            }
                        } else {
                            code = 0xFFFDu;
                        }
                    } else if (code >= 0xDC00u && code <= 0xDFFFu) {
                        code = 0xFFFDu;
                    }
                    append_utf8_codepoint(&res, code);
                    break;
                }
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

/* Find top-level key in a JSON object string starting at obj[base..end); returns value byte span [vs, ve). */
bool json_find_top_key_span(const std::string& s, size_t base, size_t end,
                            std::string_view key, size_t* vs_out, size_t* ve_out) {
    size_t i = base;
    auto skip_ws_b = [&]() {
        while (i < end && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    };
    skip_ws_b();
    if (i >= end || s[i] != '{') return false;
    ++i;
    while (i < end) {
        skip_ws_b();
        if (i >= end || s[i] == '}') return false;
        if (s[i] == ',') { ++i; continue; }
        std::string k;
        if (!parse_json_string(s, &i, &k) || i > end) return false;
        skip_ws_b();
        if (i >= end || s[i] != ':') return false;
        ++i;
        size_t vs = 0, ve = 0;
        if (!skip_json_value(s, &i, &vs, &ve) || ve > end) return false;
        if (k == key) {
            if (vs_out) *vs_out = vs;
            if (ve_out) *ve_out = ve;
            return true;
        }
    }
    return false;
}

/* Rewrite top-level choice.finish_reason == "loop_guard" -> "length" across ALL choices[i]
 * using exact JSON value spans (never mutates escaped strings inside delta.content). */
std::string rewrite_sse_loop_guard_finish_reason(const std::string& json_data) {
    if (json_data.find("loop_guard") == std::string::npos &&
        json_data.find("\\u") == std::string::npos) {
        return json_data;
    }
    size_t chs_s = 0, chs_e = 0;
    if (!json_find_top_key_span(json_data, 0, json_data.size(), "choices", &chs_s, &chs_e)) {
        return json_data;
    }
    size_t i = chs_s;
    while (i < chs_e && std::isspace(static_cast<unsigned char>(json_data[i]))) ++i;
    if (i >= chs_e || json_data[i] != '[') return json_data;
    ++i;
    std::vector<std::pair<size_t, size_t>> replace_spans;
    while (i < chs_e) {
        while (i < chs_e && std::isspace(static_cast<unsigned char>(json_data[i]))) ++i;
        if (i >= chs_e || json_data[i] == ']') break;
        if (json_data[i] == ',') { ++i; continue; }
        size_t el_s = 0, el_e = 0;
        if (!skip_json_value(json_data, &i, &el_s, &el_e) || el_e > chs_e) break;
        size_t fr_s = 0, fr_e = 0;
        if (json_find_top_key_span(json_data, el_s, el_e, "finish_reason", &fr_s, &fr_e)) {
            size_t p = fr_s;
            std::string fr_v;
            if (parse_json_string(json_data, &p, &fr_v) && p == fr_e && fr_v == "loop_guard") {
                replace_spans.emplace_back(fr_s, fr_e);
            }
        }
    }
    if (replace_spans.empty()) return json_data;
    std::string out = json_data;
    for (auto it = replace_spans.rbegin(); it != replace_spans.rend(); ++it) {
        out.replace(it->first, it->second - it->first, "\"length\"");
    }
    return out;
}

/* Find top-level key in a JSON object string; returns raw JSON slice of value. */
bool json_find_top_key(const std::string& obj, std::string_view key, std::string* raw_val) {
    size_t vs = 0, ve = 0;
    if (!json_find_top_key_span(obj, 0, obj.size(), key, &vs, &ve)) return false;
    if (raw_val) *raw_val = obj.substr(vs, ve - vs);
    return true;
}

bool json_get_string(const std::string& obj, std::string_view key, std::string* out) {
    std::string raw;
    if (!json_find_top_key(obj, key, &raw)) return false;
    size_t p = 0;
    return parse_json_string(raw, &p, out);
}

bool json_get_int64(const std::string& obj, std::string_view key, int64_t* out) {
    std::string raw;
    if (!json_find_top_key(obj, key, &raw)) return false;
    std::string t = trim_ws(raw);
    if (t.empty() || t == "null") return false;
    if (t[0] != '-' && !(t[0] >= '0' && t[0] <= '9')) return false;
    char* endp = nullptr;
    errno = 0;
    long long v = std::strtoll(t.c_str(), &endp, 10);
    if (errno == ERANGE || !endp || endp != t.c_str() + t.size()) return false;
    if (out) *out = static_cast<int64_t>(v);
    return true;
}

bool json_get_int(const std::string& obj, std::string_view key, int* out) {
    int64_t v = 0;
    if (!json_get_int64(obj, key, &v)) return false;
    if (v < INT_MIN || v > INT_MAX) return false;
    if (out) *out = static_cast<int>(v);
    return true;
}

bool json_get_double(const std::string& obj, std::string_view key, double* out) {
    std::string raw;
    if (!json_find_top_key(obj, key, &raw)) return false;
    std::string t = trim_ws(raw);
    if (t.empty() || t == "null") return false;
    if (t[0] != '-' && !(t[0] >= '0' && t[0] <= '9')) return false;
    char* endp = nullptr;
    errno = 0;
    double v = std::strtod(t.c_str(), &endp);
    if (errno == ERANGE || !endp || endp != t.c_str() + t.size() || !std::isfinite(v)) return false;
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

struct ExtraUpstreamParams {
    std::string functions_raw;
    std::string function_call_raw;
    std::string tool_choice_raw;
    std::string stop_raw;
    std::string presence_penalty_raw;
    std::string frequency_penalty_raw;
    std::string repetition_penalty_raw;
    std::string min_p_raw;
    std::string n_raw;
    std::string chat_template_kwargs_raw;
};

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
    int64_t seed,
    bool has_seed,
    int max_tokens,
    const std::string& reasoning_effort,
    bool want_logprobs,
    int top_logprobs,
    const std::string& response_format_raw = "",
    const ExtraUpstreamParams* extra = nullptr,
    bool force_close_think = false
) {
    if (!std::isfinite(temperature)) temperature = 1.0;
    if (!std::isfinite(top_p)) top_p = 0.95;
    std::string msgs = trim_ws(messages_raw);
    if (!assistant_prefill_rc.empty() && msgs.size() >= 2 && msgs.back() == ']') {
        msgs.pop_back();
        msgs = trim_ws(msgs);
        if (msgs.size() > 1 && msgs.back() != '[') msgs += ",";
        msgs += "{\"role\":\"assistant\",\"reasoning_content\":\"";
        msgs += json_escape(assistant_prefill_rc);
        /* Non-empty content ("\n") instructs OpenAI/Jinja chat templates (Nemochonk, Qwen3, DeepSeek-R1)
         * to close [THINK]/<think> deterministically before generating the final answer, whereas empty
         * content ("") keeps thinking open for continuation passes. */
        msgs += force_close_think ? "\",\"content\":\"\\n\"}]" : "\",\"content\":\"\"}]";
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
    if (extra) {
        if (!extra->functions_raw.empty()) os << ",\"functions\":" << extra->functions_raw;
        if (!extra->function_call_raw.empty()) os << ",\"function_call\":" << extra->function_call_raw;
        if (!extra->tool_choice_raw.empty()) os << ",\"tool_choice\":" << extra->tool_choice_raw;
        if (!extra->stop_raw.empty()) os << ",\"stop\":" << extra->stop_raw;
        if (!extra->presence_penalty_raw.empty()) os << ",\"presence_penalty\":" << extra->presence_penalty_raw;
        if (!extra->frequency_penalty_raw.empty()) os << ",\"frequency_penalty\":" << extra->frequency_penalty_raw;
        if (!extra->repetition_penalty_raw.empty()) os << ",\"repetition_penalty\":" << extra->repetition_penalty_raw;
        if (!extra->min_p_raw.empty()) os << ",\"min_p\":" << extra->min_p_raw;
        if (!extra->n_raw.empty()) os << ",\"n\":" << extra->n_raw;
        if (!extra->chat_template_kwargs_raw.empty()) {
            os << ",\"chat_template_kwargs\":" << extra->chat_template_kwargs_raw;
        }
    }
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

/* Verify every tool call in a serialized JSON array has a non-empty function.name
 * and valid RFC-8259 JSON in function.arguments (guards tool-safe DEER against truncated calls). */
bool all_tool_call_args_valid_json(const std::string& tool_calls_raw) {
    auto elems = json_array_elements(tool_calls_raw);
    if (elems.empty()) return false;
    for (const auto& el : elems) {
        std::string fn_raw, fn_name, fn_args;
        if (!json_find_top_key(el, "function", &fn_raw)) return false;
        if (!json_get_string(fn_raw, "name", &fn_name) || trim_ws(fn_name).empty()) return false;
        if (!json_get_string(fn_raw, "arguments", &fn_args)) return false;
        if (!is_valid_json_document(fn_args, nullptr)) return false;
    }
    return true;
}

/* Strip redundant raw XML tool-call wrappers (<function=...>...</function> or <tool_call>...</tool_call>)
 * that some chat templates emit in delta.content alongside parsed delta.tool_calls after force_close_think. */
std::string strip_leaked_tool_xml(const std::string& content, const std::string& tool_calls_raw) {
    if (tool_calls_raw.empty() || content.empty()) return content;
    const std::string trimmed = trim_ws(content);
    const std::string low = to_lower_ascii(trimmed);
    const bool is_fn_xml = (low.rfind("<function=", 0) == 0 &&
                            low.size() >= 11 && low.compare(low.size() - 11, 11, "</function>") == 0);
    const bool is_tc_xml = (low.rfind("<tool_call>", 0) == 0 &&
                            low.size() >= 12 && low.compare(low.size() - 12, 12, "</tool_call>") == 0);
    if (is_fn_xml || is_tc_xml) return "";
    return content;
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
    bool                          think_closed_by_filter = false;
    bool                          saw_reasoning_field = false;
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
 * explicit `start_in_think` continuation boundary parsing, DeepConf collapse monitor,
 * DEER marker trigger, and s1 thinking-token abort. */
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
    const std::function<bool(const std::string&)>& live_sse_cb = nullptr,
    bool start_in_think = false,
    bool prior_backend_uses_reasoning_field = false,
    const std::function<void(int, int*)>& deer_route_cb = nullptr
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
    std::map<int, ToolCallAccum> tc_accum;
    bool aborted = false;
    bool saw_sse_done = false;
    bool saw_finish_reason = false;
    bool saw_reasoning_field = false;
    std::vector<TokenLogprobInfo> reclass_lps;
    DeepConfTracker dc_tracker(deepconf_cfg ? *deepconf_cfg : DeepConfConfig{});
    ThinkCloseStreamFilter think_filter(start_in_think);

    static const char* kDeerMarkers[] = {
        "\nWait", "\nAlternatively", "\nLet me double-check",
        "\nLet's double check", "\nHold on", "Wait, let me"
    };
    int eff_deer_min_think = deer_min_think_tok;

    auto run_reasoning_monitors = [&](const std::string& r_chunk,
                                      size_t prev_r_len,
                                      const std::vector<TokenLogprobInfo>& r_lps,
                                      bool pure_reasoning_chunk) {
        if (deer_route_cb && enable_deer_trigger && pure_reasoning_chunk &&
            (prior_think_tok + pr.think_tok_est) >= 32) {
            deer_route_cb(prior_think_tok + pr.think_tok_est, &eff_deer_min_think);
        }
        if (deepconf_cfg && pure_reasoning_chunk && !r_lps.empty()) {
            /* Feed per-token so SpecDec multi-token chunks snapshot exact UTF-8-safe pre-collapse len. */
            const size_t n_lp = r_lps.size();
            if (n_lp == 1) {
                if (dc_tracker.feed(r_lps, utf8_snap_back(pr.reasoning, pr.reasoning.size()),
                                    prior_think_tok + pr.think_tok_est,
                                    deepconf_max_abort_tok)) {
                    pr.abort_reason = "deepconf_collapse";
                    aborted = true;
                    return;
                }
            } else {
                const int base_tok = prior_think_tok + pr.think_tok_est - static_cast<int>(n_lp);
                for (size_t k = 0; k < n_lp; ++k) {
                    std::vector<TokenLogprobInfo> one(1, r_lps[k]);
                    const size_t raw_approx = prev_r_len + (r_chunk.size() * (k + 1)) / n_lp;
                    const size_t approx_len = utf8_snap_back(pr.reasoning, raw_approx);
                    if (dc_tracker.feed(one, approx_len, base_tok + static_cast<int>(k + 1),
                                        deepconf_max_abort_tok)) {
                        pr.abort_reason = "deepconf_collapse";
                        aborted = true;
                        return;
                    }
                }
            }
        }

        if (enable_deer_trigger && tc_accum.empty() &&
            (prior_think_tok + pr.think_tok_est) >= eff_deer_min_think && pure_reasoning_chunk) {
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
        std::string ch0;
        bool found_ch0 = false;
        for (const auto& ch : choices) {
            int ch_idx = 0;
            if (!json_get_int(ch, "index", &ch_idx) || ch_idx == 0) {
                ch0 = ch;
                found_ch0 = true;
                break;
            }
        }
        if (!found_ch0) return;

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

        const bool pure_reasoning_chunk_r = !r_tok.empty() && pr.content.empty() && c_tok.empty();
        if (!r_tok.empty()) {
            saw_reasoning_field = true;
            const size_t prev_r_len = pr.reasoning.size();
            const bool use_lps_r = c_tok.empty() && !lps.empty();
            const int r_lps_cnt = use_lps_r ? static_cast<int>(lps.size()) : 0;
            pr.reasoning += r_tok;
            pr.think_tok_est += r_lps_cnt > 0 ? r_lps_cnt
                                              : std::max(1, static_cast<int>((r_tok.size() + 3) / 4));
            recent_tail += r_tok;
            if (recent_tail.size() > 64) recent_tail = recent_tail.substr(recent_tail.size() - 64);

            std::vector<TokenLogprobInfo> empty_lps;
            run_reasoning_monitors(r_tok, prev_r_len, use_lps_r ? lps : empty_lps, pure_reasoning_chunk_r);
            if (aborted) return;
        }

        std::string tc_arr;
        const bool has_tc_delta = json_find_top_key(delta_raw, "tool_calls", &tc_arr);
        if (has_tc_delta && think_filter.in_think()) {
            std::string rem = think_filter.flush();
            if (!rem.empty()) {
                pr.reasoning += rem;
                pr.think_tok_est += std::max(1, static_cast<int>((rem.size() + 3) / 4));
            }
            think_filter.force_exit_think();
            pr.think_closed_by_filter = true;
            for (auto& it : reclass_lps) pr.ans_logprobs.push_back(std::move(it));
            reclass_lps.clear();
        }

        if (!c_tok.empty()) {
            if (saw_reasoning_field && think_filter.in_think()) {
                /* Upstream parser backend already separates reasoning_content from content;
                 * flush any partial tag bytes to reasoning and exit think_filter cleanly. */
                std::string rem = think_filter.flush();
                if (!rem.empty()) {
                    pr.reasoning += rem;
                    pr.think_tok_est += std::max(1, static_cast<int>((rem.size() + 3) / 4));
                }
                think_filter.force_exit_think();
                pr.think_closed_by_filter = true;
                reclass_lps.clear();
            }
            if (think_filter.in_think()) {
                ThinkCloseSplit sp = think_filter.feed(c_tok);
                const bool use_lps = r_tok.empty() && !lps.empty();
                if (!sp.closed_now) {
                    /* Still inside continuation thinking: ALL tokens/logprobs route to reasoning.
                     * Preserve logprobs in case a pure reasoning_content-split backend emitted
                     * bare answer text without delta.reasoning_content or a closing tag. */
                    if (start_in_think && prior_backend_uses_reasoning_field &&
                        !saw_reasoning_field && use_lps) {
                        for (const auto& it : lps) reclass_lps.push_back(it);
                    }
                    if (!sp.reasoning_part.empty()) {
                        const size_t prev_r_len = pr.reasoning.size();
                        pr.reasoning += sp.reasoning_part;
                        pr.think_tok_est += use_lps ? static_cast<int>(lps.size())
                                                    : std::max(1, static_cast<int>((sp.reasoning_part.size() + 3) / 4));
                        recent_tail += sp.reasoning_part;
                        if (recent_tail.size() > 64) recent_tail = recent_tail.substr(recent_tail.size() - 64);
                        std::vector<TokenLogprobInfo> empty_lps;
                        run_reasoning_monitors(sp.reasoning_part, prev_r_len,
                                               use_lps ? lps : empty_lps, pr.content.empty());
                        if (aborted) return;
                    }
                } else {
                    pr.think_closed_by_filter = true;
                    reclass_lps.clear();
                    /* Closing tag seen in this chunk! Split reasoning vs answer tokens cleanly. */
                    std::vector<TokenLogprobInfo> r_lps;
                    std::vector<TokenLogprobInfo> c_lps;
                    if (use_lps) {
                        if (!sp.content_part.empty()) {
                            if (lps.size() == 1) {
                                /* Single-chunk response containing both closing tag and answer. */
                                c_lps.push_back(std::move(lps[0]));
                            } else if (sp.content_start_in_chunk != static_cast<size_t>(-1) && !c_tok.empty()) {
                                const size_t n_lp = lps.size();
                                const size_t cut = sp.content_start_in_chunk;
                                for (size_t k = 0; k < n_lp; ++k) {
                                    const size_t end_approx = (c_tok.size() * (k + 1)) / n_lp;
                                    if (end_approx > cut) c_lps.push_back(std::move(lps[k]));
                                    else r_lps.push_back(std::move(lps[k]));
                                }
                            } else {
                                c_lps = std::move(lps);
                            }
                        } else {
                            /* Chunk ended at closing tag (no answer text yet): never leak into ans_logprobs! */
                            r_lps = std::move(lps);
                        }
                    }
                    if (!sp.reasoning_part.empty()) {
                        const size_t prev_r_len = pr.reasoning.size();
                        pr.reasoning += sp.reasoning_part;
                        pr.think_tok_est += !r_lps.empty()
                            ? static_cast<int>(r_lps.size())
                            : std::max(1, static_cast<int>((sp.reasoning_part.size() + 3) / 4));
                        recent_tail += sp.reasoning_part;
                        if (recent_tail.size() > 64) recent_tail = recent_tail.substr(recent_tail.size() - 64);
                        if (!r_lps.empty() && pr.content.empty() && !sp.closed_now) {
                            run_reasoning_monitors(sp.reasoning_part, prev_r_len, r_lps, true);
                            if (aborted) return;
                        }
                    } else if (!r_lps.empty()) {
                        pr.think_tok_est += static_cast<int>(r_lps.size());
                    }
                    if (!sp.content_part.empty()) {
                        pr.content += sp.content_part;
                        pr.ans_tok_est += !c_lps.empty()
                            ? static_cast<int>(c_lps.size())
                            : std::max(1, static_cast<int>((sp.content_part.size() + 3) / 4));
                        for (auto& it : c_lps) pr.ans_logprobs.push_back(std::move(it));
                    }
                }
            } else {
                ThinkCloseSplit sp = think_filter.feed(c_tok);
                if (!sp.content_part.empty()) {
                    pr.content += sp.content_part;
                    const bool use_lps_for_ans = r_tok.empty() && !lps.empty();
                    pr.ans_tok_est += use_lps_for_ans ? static_cast<int>(lps.size())
                                                      : std::max(1, static_cast<int>((sp.content_part.size() + 3) / 4));
                    if (use_lps_for_ans) {
                        for (auto& it : lps) pr.ans_logprobs.push_back(std::move(it));
                    }
                }
            }
        }

        if (has_tc_delta) {
            for (const auto& tc : json_array_elements(tc_arr)) {
                int idx = 0;
                if (!json_get_int(tc, "index", &idx)) idx = static_cast<int>(tc_accum.size());
                if (idx < 0 || idx >= 4096) continue;
                auto& slot = tc_accum[idx];
                std::string id_s, type_s, fn_raw, fn_name, fn_args;
                if (json_get_string(tc, "id", &id_s) && !id_s.empty()) slot.id = id_s;
                if (json_get_string(tc, "type", &type_s) && !type_s.empty()) slot.type = type_s;
                if (json_find_top_key(tc, "function", &fn_raw)) {
                    if (json_get_string(fn_raw, "name", &fn_name)) slot.name += fn_name;
                    if (json_get_string(fn_raw, "arguments", &fn_args)) slot.arguments += fn_args;
                }
            }
            if (r_tok.empty() && c_tok.empty() && !lps.empty()) {
                pr.ans_tok_est += static_cast<int>(lps.size());
                for (auto& it : lps) pr.ans_logprobs.push_back(std::move(it));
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
    bool chunk_in_trailers = false;
    size_t chunk_trailer_bytes = 0;
    bool chunk_eof = false;
    std::string chunk_raw;
    static constexpr size_t kMaxUpstreamChunkLine = 4096;
    static constexpr size_t kMaxUpstreamTrailerBytes = 16384;
    static constexpr unsigned long long kMaxUpstreamChunkSize = 64ull * 1024ull * 1024ull;

    auto feed_body = [&](std::string_view data) {
        if (!chunked) {
            feed_sse_bytes(data);
            return;
        }
        chunk_raw.append(data.data(), data.size());
        while (!aborted && !chunk_eof) {
            if (chunk_in_trailers) {
                size_t nl = chunk_raw.find('\n');
                if (nl == std::string::npos) {
                    if (chunk_raw.size() > kMaxUpstreamChunkLine) {
                        pr.error = "upstream chunk trailer line too long";
                        aborted = true;
                    }
                    break;
                }
                if (nl == 0 || chunk_raw[nl - 1] != '\r') {
                    pr.error = "malformed upstream chunk trailer";
                    aborted = true;
                    break;
                }
                chunk_trailer_bytes += nl + 1;
                if (chunk_trailer_bytes > kMaxUpstreamTrailerBytes) {
                    pr.error = "upstream chunk trailers too large";
                    aborted = true;
                    break;
                }
                const bool end_trailers = (nl == 1);
                chunk_raw.erase(0, nl + 1);
                if (end_trailers) {
                    chunk_eof = true;
                    break;
                }
                continue;
            }
            if (chunk_need_crlf) {
                if (chunk_raw.size() < 2) break;
                if (chunk_raw[0] != '\r' || chunk_raw[1] != '\n') {
                    pr.error = "missing CRLF after upstream chunk data";
                    aborted = true;
                    break;
                }
                chunk_raw.erase(0, 2);
                chunk_need_crlf = false;
            }
            if (chunk_rem == 0) {
                size_t crlf = chunk_raw.find("\r\n");
                if (crlf == std::string::npos) {
                    if (chunk_raw.size() > kMaxUpstreamChunkLine) {
                        pr.error = "upstream chunk header line too long";
                        aborted = true;
                    }
                    break;
                }
                if (crlf > kMaxUpstreamChunkLine) {
                    pr.error = "upstream chunk header line too long";
                    aborted = true;
                    break;
                }
                std::string hex_s = trim_ws(chunk_raw.substr(0, crlf));
                size_t semi = hex_s.find(';');
                if (semi != std::string::npos) hex_s = trim_ws(hex_s.substr(0, semi));
                chunk_raw.erase(0, crlf + 2);
                unsigned long long sz = 0;
                if (!parse_strict_uint64(hex_s, 16, &sz) || sz > kMaxUpstreamChunkSize) {
                    pr.error = "malformed upstream chunk size";
                    aborted = true;
                    break;
                }
                if (sz == 0) {
                    chunk_in_trailers = true;
                    continue;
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
    if (!aborted && think_filter.in_think()) {
        std::string rem = think_filter.flush();
        if (!rem.empty()) {
            pr.reasoning += rem;
            pr.think_tok_est += std::max(1, static_cast<int>((rem.size() + 3) / 4));
        }
    }

    /* On pure reasoning_content-split backends (earlier pass emitted delta.reasoning_content),
     * a prefilled continuation/probe/wrap-up pass may emit 0 delta.reasoning_content chunks and
     * emit bare delta.content with no closing tag. Reclassify it back to pr.content (along with
     * its token estimate and logprobs) without disturbing hybrid tag-based passes or unclosed tags. */
    if (!aborted && start_in_think && prior_backend_uses_reasoning_field &&
        !saw_reasoning_field && !think_filter.saw_close() && !pr.think_closed_by_filter &&
        pr.abort_reason.empty() && pr.content.empty() && !pr.reasoning.empty() &&
        !has_unclosed_think_tag(pr.reasoning)) {
        pr.content = std::move(pr.reasoning);
        pr.reasoning.clear();
        pr.ans_tok_est = pr.think_tok_est;
        pr.think_tok_est = 0;
        pr.ans_logprobs = std::move(reclass_lps);
        reclass_lps.clear();
        pr.think_closed_by_filter = true;
    }

    if (pr.error.empty() && !aborted) {
        if (!headers_done) {
            pr.error = "upstream closed connection before HTTP headers";
        } else if (!saw_sse_done && !saw_finish_reason) {
            if (!chunk_eof) {
                pr.error = "upstream closed connection prematurely (truncated SSE stream)";
            } else if (pr.content.empty() && pr.reasoning.empty() && tc_accum.empty()) {
                pr.error = "upstream closed connection prematurely without response";
            }
        }
    }

    if (!tc_accum.empty()) {
        std::ostringstream tcos;
        tcos << "[";
        bool first_tc = true;
        for (const auto& kv : tc_accum) {
            if (!first_tc) tcos << ",";
            first_tc = false;
            tcos << "{\"id\":\"" << json_escape(kv.second.id)
                 << "\",\"type\":\"" << json_escape(kv.second.type)
                 << "\",\"function\":{\"name\":\"" << json_escape(kv.second.name)
                 << "\",\"arguments\":\"" << json_escape(kv.second.arguments) << "\"}}";
        }
        tcos << "]";
        pr.tool_calls_raw = tcos.str();
    }

    if (pr.abort_reason == "deepconf_collapse") {
        pr.safe_reasoning = dc_tracker.has_safe()
            ? pr.reasoning.substr(0, utf8_snap_back(pr.reasoning, dc_tracker.safe_reasoning_len()))
            : "";
    } else {
        pr.safe_reasoning = pr.reasoning;
    }

    pr.saw_sse_done = saw_sse_done;
    pr.saw_reasoning_field = saw_reasoning_field;
    if (think_filter.saw_close()) pr.think_closed_by_filter = true;
    pr.ok = pr.error.empty();
    return pr;
}

}  /* namespace */

/* ================================================================ Pure Public Helpers */

DeepConfTracker::DeepConfTracker(const DeepConfConfig& cfg) : cfg_(cfg) {
    if (cfg_.window < 1) cfg_.window = 1;
    if (cfg_.stride <= 0 || cfg_.stride > cfg_.window) cfg_.stride = cfg_.window;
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
    const size_t w_sz = static_cast<size_t>(cfg_.window);
    const size_t step = static_cast<size_t>(cfg_.stride);
    for (const auto& it : lps) {
        if (!std::isfinite(it.logprob)) continue;
        win_lps_.push_back(it.logprob);
        if (win_lps_.size() > w_sz) {
            win_lps_.erase(win_lps_.begin(), win_lps_.begin() + static_cast<ptrdiff_t>(win_lps_.size() - w_sz));
        }
        ++new_since_eval_;
        if (win_lps_.size() >= w_sz && new_since_eval_ >= step) {
            double sum = 0.0;
            for (double v : win_lps_) sum += v;
            const double w_mean = sum / static_cast<double>(win_lps_.size());
            new_since_eval_ = 0;
            if (step >= w_sz) {
                win_lps_.clear();
            }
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

ThinkCloseStreamFilter::ThinkCloseStreamFilter(bool start_in_think)
    : in_think_(start_in_think) {}

ThinkCloseSplit ThinkCloseStreamFilter::feed(const std::string& chunk) {
    ThinkCloseSplit out{};
    if (!in_think_) {
        size_t s = 0;
        if (strip_leading_ws_) {
            while (s < chunk.size() && std::isspace(static_cast<unsigned char>(chunk[s]))) ++s;
            if (s < chunk.size()) strip_leading_ws_ = false;
        }
        out.content_part = chunk.substr(s);
        out.content_start_in_chunk = (s < chunk.size()) ? s : static_cast<size_t>(-1);
        return out;
    }

    const size_t prev_pending = pending_.size();
    pending_ += chunk;
    const std::string low = to_lower_ascii(pending_);
    const size_t pos1 = low.find("[/think]");
    const size_t pos2 = low.find("</think>");
    size_t pos = std::string::npos;
    if (pos1 != std::string::npos && (pos2 == std::string::npos || pos1 < pos2)) pos = pos1;
    else if (pos2 != std::string::npos) pos = pos2;

    if (pos != std::string::npos) {
        out.reasoning_part = pending_.substr(0, pos);
        size_t tail_start = pos + 8;
        while (tail_start < pending_.size() &&
               std::isspace(static_cast<unsigned char>(pending_[tail_start]))) {
            ++tail_start;
        }
        out.content_part = pending_.substr(tail_start);
        out.closed_now = true;
        in_think_ = false;
        saw_close_ = true;
        strip_leading_ws_ = out.content_part.empty();
        if (!out.content_part.empty()) {
            out.content_start_in_chunk = (tail_start >= prev_pending) ? (tail_start - prev_pending) : 0;
        }
        pending_.clear();
        return out;
    }

    /* Hold back any trailing bytes that could be the prefix of `[/think]` or `</think>`. */
    static constexpr std::string_view kTag1 = "[/think]";
    static constexpr std::string_view kTag2 = "</think>";
    size_t hold = 0;
    const size_t max_hold = std::min<size_t>(7, low.size());
    for (size_t k = max_hold; k >= 1; --k) {
        std::string_view suf(low.data() + (low.size() - k), k);
        if (kTag1.substr(0, k) == suf || kTag2.substr(0, k) == suf) {
            hold = k;
            break;
        }
    }
    if (pending_.size() > hold) {
        out.reasoning_part = pending_.substr(0, pending_.size() - hold);
        pending_.erase(0, pending_.size() - hold);
    }
    return out;
}

std::string ThinkCloseStreamFilter::flush() {
    std::string rem;
    if (in_think_ && !pending_.empty()) {
        rem = std::move(pending_);
    }
    pending_.clear();
    return rem;
}

void ThinkCloseStreamFilter::force_exit_think() {
    in_think_ = false;
    strip_leading_ws_ = false;
    pending_.clear();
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
    size_t pos1 = low.find("[/think]");
    size_t pos2 = low.find("</think>");
    size_t pos = std::string::npos;
    size_t len = 8;
    if (pos1 != std::string::npos && (pos2 == std::string::npos || pos1 < pos2)) {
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

std::string utf8_snap_back_public(const std::string& s, size_t pos) {
    return s.substr(0, utf8_snap_back(s, pos));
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
    auto binary_entropy_lower = [](double p) -> double {
        double pc = std::max(0.0, std::min(1.0, p));
        double qc = 1.0 - pc;
        double h = 0.0;
        if (pc > 1e-12) h -= pc * std::log(pc);
        if (qc > 1e-12) h -= qc * std::log(qc);
        /* If top-1 has mass < 0.5, remaining probability mass guarantees non-trivial uncertainty. */
        if (pc < 0.5) h = std::max(h, std::log(2.0));
        return h;
    };
    double lp_sum = 0.0;
    size_t lp_cnt = 0;
    double ent_sum = 0.0;
    size_t ent_cnt = 0;
    for (const auto& it : items) {
        if (!std::isfinite(it.logprob)) continue;
        lp_sum += it.logprob;
        ++lp_cnt;
        if (!it.top_logprobs.empty()) {
            double z = 0.0;
            std::vector<double> ps;
            ps.reserve(it.top_logprobs.size());
            for (double v : it.top_logprobs) {
                if (!std::isfinite(v)) continue;
                double p = std::exp(std::max(-30.0, std::min(0.0, v)));
                ps.push_back(p);
                z += p;
            }
            if (ps.empty()) {
                ent_sum += binary_entropy_lower(std::exp(std::max(-30.0, std::min(0.0, it.logprob))));
                ++ent_cnt;
            } else if (ps.size() == 1) {
                /* Do NOT report 0.0 entropy for top_k=1 regardless of probability! */
                ent_sum += binary_entropy_lower(ps[0]);
                ++ent_cnt;
            } else if (z > 1.0) {
                double h = 0.0;
                for (double p : ps) {
                    double q = p / z;
                    if (q > 1e-12) h -= q * std::log(q);
                }
                ent_sum += h;
                ++ent_cnt;
            } else {
                /* Preserve tail mass (1 - sum p_i) instead of renormalizing it away. */
                double h = 0.0;
                for (double p : ps) {
                    if (p > 1e-12) h -= p * std::log(p);
                }
                double p_tail = 1.0 - z;
                if (p_tail > 1e-12) h -= p_tail * std::log(p_tail);
                ent_sum += h;
                ++ent_cnt;
            }
        } else {
            ent_sum += binary_entropy_lower(std::exp(std::max(-30.0, std::min(0.0, it.logprob))));
            ++ent_cnt;
        }
    }
    if (lp_cnt == 0) return {-99.0, 99.0};
    double mean_lp = lp_sum / static_cast<double>(lp_cnt);
    double mean_ent = ent_cnt > 0 ? (ent_sum / static_cast<double>(ent_cnt)) : 99.0;
    return {mean_lp, mean_ent};
}

bool reload_live_ctrl_locked(const std::string& path, v4::LiveCtrlBlock* out, std::string* err) {
    if (path.empty()) {
        if (err) *err = "empty live_ctrl path";
        return false;
    }
    LiveCtrlFlock flock_guard(path, /*exclusive=*/false);
    if (!flock_guard.locked()) {
        if (err) *err = "failed to lock " + path + ".lock";
        return false;
    }
    return v4::load_live_ctrl_file(path, out, err);
}

bool enqueue_live_ctrl_locked(
    const std::string& path,
    v4::LiveCtrlBlock* mem_blk,
    const v4::RoutePolicy& pol,
    bool master_enable,
    bool pin_exact_policy,
    bool allow_alpha_head,
    int32_t hint_route,
    std::string* err,
    uint64_t* out_req_seq,
    bool ensure_log_think_proj
) {
    if (path.empty() || !mem_blk) {
        if (err) *err = "invalid arguments to enqueue_live_ctrl_locked";
        return false;
    }
    LiveCtrlFlock flock_guard(path, /*exclusive=*/true);
    if (!flock_guard.locked()) {
        if (err) *err = "failed to lock " + path + ".lock";
        return false;
    }
    const uint32_t mem_seq = mem_blk->ctrl_seq;
    v4::LiveCtrlBlock disk_blk{};
    if (v4::load_live_ctrl_file(path, &disk_blk)) {
        /* Always adopt disk body (handles external edits AND ctrl_seq resets!) and keep monotonic ctrl_seq. */
        const uint32_t disk_seq = disk_blk.ctrl_seq;
        *mem_blk = disk_blk;
        mem_blk->ctrl_seq = std::max(disk_seq, mem_seq);
    }
    if (ensure_log_think_proj) {
        mem_blk->flags |= v4::kFlagLogThinkProj;
    }
    const uint64_t seq = v4::enqueue_live_ctrl_request(
        mem_blk, pol, master_enable, pin_exact_policy, allow_alpha_head, hint_route);
    if (out_req_seq) *out_req_seq = seq;
    return v4::save_live_ctrl_atomic(path, *mem_blk, err);
}

bool load_deer_router_json(const std::string& path, DeerRouterConfig* out, std::string* err) {
    if (path.empty() || !out) {
        if (err) *err = "empty deer_router path";
        return false;
    }
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "cannot open deer_router JSON: " + path;
        return false;
    }
    std::string raw;
    char buf[4096];
    while (true) {
        size_t n = std::fread(buf, 1, sizeof(buf), f);
        if (n == 0) break;
        raw.append(buf, n);
        if (raw.size() > 1024u * 1024u) {
            std::fclose(f);
            if (err) *err = "deer_router JSON too large";
            return false;
        }
    }
    std::fclose(f);

    DeerRouterConfig cfg{};
    for (int i = 0; i < v4::kProjDim; ++i) {
        cfg.w[i] = 0.0f;
        cfg.mean_x[i] = 0.0f;
        cfg.std_x[i] = 1.0f;
    }

    auto parse_float_arr = [&](const char* key, float dst[v4::kProjDim], bool required) -> bool {
        std::string arr_raw;
        if (!json_find_top_key(raw, key, &arr_raw)) return !required;
        auto elems = json_array_elements(arr_raw);
        if (static_cast<int>(elems.size()) != v4::kProjDim) {
            if (err) *err = std::string("deer_router '") + key + "' must have 64 elements";
            return false;
        }
        for (int i = 0; i < v4::kProjDim; ++i) {
            std::string s = trim_ws(elems[static_cast<size_t>(i)]);
            char* endp = nullptr;
            errno = 0;
            double v = std::strtod(s.c_str(), &endp);
            if (errno == ERANGE || !endp || endp == s.c_str() || !std::isfinite(v)) {
                if (err) *err = std::string("deer_router invalid float in '") + key + "'";
                return false;
            }
            dst[i] = static_cast<float>(v);
        }
        return true;
    };

    if (!parse_float_arr("w", cfg.w, true)) return false;
    if (!parse_float_arr("mean_x", cfg.mean_x, false)) return false;
    if (!parse_float_arr("std_x", cfg.std_x, false)) return false;
    for (int i = 0; i < v4::kProjDim; ++i) {
        if (!std::isfinite(cfg.std_x[i]) || std::fabs(cfg.std_x[i]) < 1e-8f) cfg.std_x[i] = 1.0f;
    }
    double dv = 0.0;
    int iv = 0;
    if (json_get_double(raw, "bias", &dv) && std::isfinite(dv)) cfg.bias = static_cast<float>(dv);
    if (json_get_double(raw, "fast_max_log2_tok", &dv) && std::isfinite(dv)) cfg.fast_max_log2_tok = static_cast<float>(dv);
    if (json_get_double(raw, "med_max_log2_tok", &dv) && std::isfinite(dv)) cfg.med_max_log2_tok = static_cast<float>(dv);
    if (json_get_int(raw, "fast_min_think", &iv) && iv >= 16) cfg.fast_min_think = iv;
    if (json_get_int(raw, "med_min_think", &iv) && iv >= 16) cfg.med_min_think = iv;
    if (json_get_int(raw, "deep_min_think", &iv) && iv >= 16) cfg.deep_min_think = iv;
    if (json_get_double(raw, "fast_conf_thr", &dv) && std::isfinite(dv)) cfg.fast_conf_thr = dv;
    if (json_get_double(raw, "med_conf_thr", &dv) && std::isfinite(dv)) cfg.med_conf_thr = dv;
    if (json_get_double(raw, "deep_conf_thr", &dv) && std::isfinite(dv)) cfg.deep_conf_thr = dv;
    if (json_get_double(raw, "fast_eat_max_entropy", &dv) && std::isfinite(dv)) cfg.fast_eat_max_entropy = dv;
    if (json_get_double(raw, "med_eat_max_entropy", &dv) && std::isfinite(dv)) cfg.med_eat_max_entropy = dv;
    if (json_get_double(raw, "deep_eat_max_entropy", &dv) && std::isfinite(dv)) cfg.deep_eat_max_entropy = dv;
    if (json_get_int(raw, "fast_max_probes", &iv) && iv >= 0 && iv <= 8) cfg.fast_max_probes = iv;
    if (json_get_int(raw, "med_max_probes", &iv) && iv >= 0 && iv <= 8) cfg.med_max_probes = iv;
    if (json_get_int(raw, "deep_max_probes", &iv) && iv >= 0 && iv <= 8) cfg.deep_max_probes = iv;
    cfg.enabled = true;
    *out = cfg;
    return true;
}

DeerRouteDecision eval_deer_router(const DeerRouterConfig& cfg, const float p_last[v4::kProjDim]) {
    DeerRouteDecision out{};
    double norm2 = 0.0;
    for (int i = 0; i < v4::kProjDim; ++i) {
        const double v = std::isfinite(p_last[i]) ? static_cast<double>(p_last[i]) : 0.0;
        norm2 += v * v;
    }
    const double inv_norm = (norm2 > 1e-12) ? (1.0 / std::sqrt(norm2)) : 0.0;
    double pred = static_cast<double>(cfg.bias);
    for (int i = 0; i < v4::kProjDim; ++i) {
        const double u = (std::isfinite(p_last[i]) ? static_cast<double>(p_last[i]) : 0.0) * inv_norm;
        const double z = (u - static_cast<double>(cfg.mean_x[i])) / static_cast<double>(cfg.std_x[i]);
        pred += static_cast<double>(cfg.w[i]) * z;
    }
    out.pred_log2_tok = static_cast<float>(pred);
    if (pred < static_cast<double>(cfg.fast_max_log2_tok)) {
        out.tier            = 0;
        out.min_think_tok   = cfg.fast_min_think;
        out.conf_thr        = cfg.fast_conf_thr;
        out.eat_max_entropy = cfg.fast_eat_max_entropy;
        out.max_probes      = cfg.fast_max_probes;
    } else if (pred < static_cast<double>(cfg.med_max_log2_tok)) {
        out.tier            = 1;
        out.min_think_tok   = cfg.med_min_think;
        out.conf_thr        = cfg.med_conf_thr;
        out.eat_max_entropy = cfg.med_eat_max_entropy;
        out.max_probes      = cfg.med_max_probes;
    } else {
        out.tier            = 2;
        out.min_think_tok   = cfg.deep_min_think;
        out.conf_thr        = cfg.deep_conf_thr;
        out.eat_max_entropy = cfg.deep_eat_max_entropy;
        out.max_probes      = cfg.deep_max_probes;
    }
    return out;
}

bool lookup_prompt_p_last_by_tag(const std::string& telem_path, uint32_t req_tag, float out_p_last[v4::kProjDim]) {
    if (telem_path.empty() || req_tag == 0u || !out_p_last) return false;
    v4::LiveTelemBlock tb{};
    if (!v4::load_live_telem_file(telem_path, &tb)) return false;
    uint64_t best_seq = 0;
    int best_idx = -1;
    for (int i = 0; i < v4::kPromptRingCap; ++i) {
        const auto& ent = tb.prompts[i];
        if (ent.seq_id != 0ULL && ent.req_tag == req_tag && ent.seq_id >= best_seq) {
            best_seq = ent.seq_id;
            best_idx = i;
        }
    }
    if (best_idx < 0) return false;
    double norm2 = 0.0;
    for (int j = 0; j < v4::kProjDim; ++j) {
        const float v = tb.prompts[best_idx].p_last[j];
        out_p_last[j] = std::isfinite(v) ? v : 0.0f;
        norm2 += static_cast<double>(out_p_last[j]) * static_cast<double>(out_p_last[j]);
    }
    return norm2 > 1e-12;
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
    const bool is_matrix  = contains_any(low, {"matrix", "2d array", "json 2d", "arc-agi", "arc puzzle", "arc grid", "grid", "0,0,0", "[[0"});
    const bool is_loop    = contains_any(low, {"bfs", "state_patch", "loop_trap", "transition table", "fixpoint"});
    const bool is_code    = contains_any(low, {"python", "rust", "c++", "typescript", "sql", "def ", "fn ",
                                               "implement a function", "write a function", "compile", "kernel", "debug", "refactor", "git "});
    const bool is_math    = contains_any(low, {"frobenius", "prove", "theorem", "tsptw", "combinatorics",
                                               "integral", "algebra", "optimal", "dsu", "recurrence", "arc length"});
    const bool is_long    = (full_ctx_chars > 4000) || contains_any(low, {"release_notes", "needle", "memo", "long_context", "document"});
    const bool is_creative = contains_any(low, {"haiku", "poem", "story", "acrostic", "lipogram", "sonnet",
                                                "limerick", "novel", "without using the letter", "forbidden letter",
                                                "prose paragraph"});

    /* Never creative-bypass tool-calling agent turns (coding/agent tickets often contain words like
     * "story" or "poem" in tool outputs or user instructions!). */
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
    /* Evaluate math before code when both are weakly matched, and preserve code steering on cybersecurity/CTF tasks. */
    if (is_math && !is_code) {
        if (!is_refusal) {
            dec.task_type = "math_frontier_reasoning";
            dec.hint_route = 0;
        }
        dec.policy.bank_alpha[4] = std::max(dec.policy.bank_alpha[4], 0.022f);
        dec.policy.bank_alpha[5] = std::max(dec.policy.bank_alpha[5], 0.095f);
    } else if (is_code) {
        if (!is_refusal) {
            dec.task_type = "coding_engineering";
            dec.hint_route = 1;
        }
        dec.policy.bank_alpha[4] = std::max(dec.policy.bank_alpha[4], 0.020f);
        dec.policy.bank_alpha[5] = std::max(dec.policy.bank_alpha[5], 0.095f);
    } else if (is_math) {
        if (!is_refusal) {
            dec.task_type = "math_frontier_reasoning";
            dec.hint_route = 0;
        }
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
    std::atomic<int>        listen_fd{ -1 };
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

    bool enqueue_gpu_policy(const V7PromptDecision& dec, bool gpu_master_override = false, bool use_override = false, uint32_t* out_req_tag = nullptr) {
        if (!has_live_ctrl || cfg.live_ctrl_path.empty()) return false;
        std::lock_guard<std::mutex> lk(ctrl_mu);
        std::string lerr;
        uint64_t rseq = 0;
        const bool eff_master = use_override ? gpu_master_override : dec.master_enable;
        const bool pin_exact  = cfg.preserve_base_policy ? true : !eff_master;
        const bool want_log   = cfg.deer_router.enabled;
        if (!enqueue_live_ctrl_locked(cfg.live_ctrl_path, &ctrl, dec.policy,
                                      eff_master, pin_exact,
                                      cfg.allow_alpha_head && !cfg.preserve_base_policy,
                                      dec.hint_route, &lerr, &rseq, want_log)) {
            std::fprintf(stderr, "ocast-v7-gateway: enqueue_gpu_policy failed: %s\n", lerr.c_str());
            return false;
        }
        if (out_req_tag) *out_req_tag = static_cast<uint32_t>(rseq & 0xFFFFFFFFu);
        std::lock_guard<std::mutex> slk(stats_mu);
        stats.gpu_enqueues_total += 1;
        return true;
    }

    void handle_client(int cfd) {
        struct timeval hdr_tv{};
        hdr_tv.tv_sec = std::max(1, cfg.client_header_timeout_sec);
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &hdr_tv, sizeof(hdr_tv));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &hdr_tv, sizeof(hdr_tv));

        std::string req;
        char buf[8192];
        size_t hend = std::string::npos;
        bool has_cl = false;
        size_t content_len = 0;
        bool is_chunked = false;
        bool sent_continue = false;
        IncrementalChunkDecoder chunk_dec;
        bool bad_request = false;
        bool too_large = false;

        while (true) {
            ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            if (hend == std::string::npos) {
                req.append(buf, static_cast<size_t>(n));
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
                        std::string_view initial(req.data() + hend + 4, req.size() - (hend + 4));
                        int rc = chunk_dec.feed(initial, kMaxRequestBodyBytes);
                        req.resize(hend + 4);
                        if (rc == 1) break;
                        if (rc == -2) { too_large = true; break; }
                        if (rc < 0) { bad_request = true; break; }
                    } else {
                        std::string cl_val;
                        if (find_http_header(hdrs, "content-length", &cl_val)) {
                            unsigned long long parsed = 0;
                            if (!parse_strict_uint64(cl_val, 10, &parsed)) {
                                bad_request = true;
                                break;
                            }
                            if (parsed > kMaxRequestBodyBytes) {
                                too_large = true;
                                break;
                            }
                            has_cl = true;
                            content_len = static_cast<size_t>(parsed);
                            if (req.size() >= hend + 4 + content_len) break;
                        } else {
                            break;
                        }
                    }
                }
            } else if (is_chunked) {
                int rc = chunk_dec.feed(std::string_view(buf, static_cast<size_t>(n)), kMaxRequestBodyBytes);
                if (rc == 1) break;
                if (rc == -2) { too_large = true; break; }
                if (rc < 0) { bad_request = true; break; }
            } else {
                req.append(buf, static_cast<size_t>(n));
                if (req.size() >= hend + 4 + content_len) break;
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
        if (is_chunked && chunk_dec.state != IncrementalChunkDecoder::State::Done) {
            send_json(cfd, 400, "{\"error\":\"truncated chunked request body\"}");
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
        std::string body = is_chunked ? std::move(chunk_dec.body) : req.substr(hend + 4, content_len);
        req.clear();

        if (method == "GET" && (path == "/health" || path == "/v1/health")) {
            V7GatewayStats st;
            { std::lock_guard<std::mutex> lk(stats_mu); st = stats; }
            std::ostringstream os;
            os << "{\"ok\":true,\"service\":\"opencast-v7-gateway\",\"requests_total\":" << st.requests_total
               << ",\"creative_bypass_total\":" << st.creative_bypass_total
               << ",\"deer_probes_total\":" << st.deer_probes_total
               << ",\"deer_accepted_total\":" << st.deer_accepted_total
               << ",\"deer_routed_fast_total\":" << st.deer_routed_fast_total
               << ",\"deer_routed_med_total\":" << st.deer_routed_med_total
               << ",\"deer_routed_deep_total\":" << st.deer_routed_deep_total
               << ",\"deer_routed_miss_total\":" << st.deer_routed_miss_total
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
        ExtraUpstreamParams extra{};
        auto load_non_null_raw = [&](const char* key, std::string* dst) {
            std::string v;
            if (json_find_top_key(body, key, &v) && trim_ws(v) != "null" && !trim_ws(v).empty()) {
                *dst = std::move(v);
            }
        };
        load_non_null_raw("functions", &extra.functions_raw);
        if (!extra.functions_raw.empty() && json_array_elements(extra.functions_raw).empty()) {
            extra.functions_raw.clear();
        }
        load_non_null_raw("function_call", &extra.function_call_raw);
        load_non_null_raw("tool_choice", &extra.tool_choice_raw);
        load_non_null_raw("stop", &extra.stop_raw);
        load_non_null_raw("presence_penalty", &extra.presence_penalty_raw);
        load_non_null_raw("frequency_penalty", &extra.frequency_penalty_raw);
        load_non_null_raw("repetition_penalty", &extra.repetition_penalty_raw);
        load_non_null_raw("min_p", &extra.min_p_raw);
        load_non_null_raw("n", &extra.n_raw);
        load_non_null_raw("chat_template_kwargs", &extra.chat_template_kwargs_raw);
        int64_t req_n = 1;
        if (!extra.n_raw.empty()) {
            if (!json_get_int64(body, "n", &req_n) || req_n < 1) {
                send_json(cfd, 400, "{\"error\":\"n must be a positive integer\"}");
                return;
            }
        }
        const bool multi_choice = (req_n > 1);

        std::string response_format_raw;
        json_find_top_key(body, "response_format", &response_format_raw);
        if (trim_ws(response_format_raw) == "null") response_format_raw.clear();
        const bool strict_json_req = is_strict_json_requested(body);
        const bool require_json_obj = is_json_object_requested(body);

        double temperature = 1.0, top_p = 0.95;
        int top_k = 20, max_tokens = -1;
        int64_t seed = 42;
        bool has_seed = json_get_int64(body, "seed", &seed);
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
        if (multi_choice && !want_stream) {
            send_json(cfd, 400, "{\"error\":\"n > 1 requires stream=true on v7 gateway\"}");
            return;
        }
        bool client_include_usage = false;
        {
            std::string so_raw;
            if (json_find_top_key(body, "stream_options", &so_raw) && !so_raw.empty() && so_raw[0] == '{') {
                json_get_bool(so_raw, "include_usage", &client_include_usage);
            }
        }
        std::string reasoning_effort;
        json_get_string(body, "reasoning_effort", &reasoning_effort);

        auto [prompt_txt, ctx_chars] = extract_prompt_info(messages_raw);

        /* 1. Reload live_ctrl.bin from disk (flock shared) before classifying so external slider/flag updates apply immediately. */
        v4::RoutePolicy base_pol{};
        bool gpu_cond_abl = false;
        bool gpu_base_master = true;
        if (has_live_ctrl && !cfg.live_ctrl_path.empty()) {
            v4::LiveCtrlBlock fresh{};
            if (reload_live_ctrl_locked(cfg.live_ctrl_path, &fresh)) {
                std::lock_guard<std::mutex> lk(ctrl_mu);
                const uint32_t prev_seq = ctrl.ctrl_seq;
                ctrl = fresh;
                if (fresh.ctrl_seq < prev_seq) {
                    /* File was recreated/reset; adopt fresh body while preserving monotonic ctrl_seq. */
                    ctrl.ctrl_seq = prev_seq;
                }
            }
            std::lock_guard<std::mutex> lk(ctrl_mu);
            base_pol = ctrl.policies[0];
            gpu_cond_abl = ((ctrl.flags & v4::kFlagConditionalAbl) != 0u);
            gpu_base_master = ((ctrl.flags & v4::kFlagMasterEnable) != 0u);
        }
        const bool has_tools = !tools_raw.empty() || !extra.functions_raw.empty();
        V7PromptDecision dec{};
        if (cfg.preserve_base_policy) {
            dec.task_type = "base_policy_preserved";
            dec.master_enable = true;
            dec.hint_route = 0;
            dec.policy = base_pol;
        } else {
            dec = classify_and_build_policy(prompt_txt, ctx_chars, base_pol, max_tokens, cfg, gpu_cond_abl, has_tools);
        }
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
        const bool allow_tools_ttc = (!has_tools) || cfg.tool_ttc_enabled;
        const bool allow_s1 = cfg.s1_budget_forcing && dec.master_enable && max_tokens >= 4096 &&
                              max_tokens > (cfg.s1_min_answer_tokens + 256) && allow_tools_ttc && !multi_choice;
        const int s1_cap_total = allow_s1
            ? std::min(max_tokens - cfg.s1_min_answer_tokens,
                       static_cast<int>(std::llround(static_cast<double>(max_tokens) * cfg.s1_think_cap_ratio)))
            : -1;
        const bool allow_deepconf_req = cfg.deepconf_backtrack && dec.master_enable &&
                                        !has_tools && !multi_choice && cfg.deepconf_max_rewinds > 0 &&
                                        (max_tokens < 0 || max_tokens >= 2500);
        const bool allow_deer_req = (cfg.deer_early_exit || cfg.cost_aware_deer_eat) &&
                                    dec.master_enable && allow_tools_ttc && !multi_choice;
        const bool want_lp = (allow_deer_req || allow_s1 || allow_deepconf_req);

        /* Zero-latency live SSE passthrough when no mid-stream or post-stream proxy modification can fire
         * (e.g. 100% of tool-calling agent turns, multi-choice streams, creative bypass non-JSON streams, or all TTC disabled). */
        const bool can_struct_guard_fire =
            cfg.struct_guard && !has_tools && !multi_choice && cfg.struct_guard_max_repairs > 0 &&
            (dec.master_enable || strict_json_req);
        const bool live_passthrough_sse =
            want_stream && !allow_s1 && !allow_deer_req && !allow_deepconf_req && !can_struct_guard_fire;

        DeepConfConfig dc_cfg{};
        dc_cfg.window        = cfg.deepconf_window;
        dc_cfg.min_think_tok = cfg.deepconf_min_think_tok;
        dc_cfg.max_think_tok = cfg.deepconf_max_think_tok;
        dc_cfg.conf_thr      = cfg.deepconf_conf_thr;
        dc_cfg.streak        = cfg.deepconf_streak;

        int total_pt = 0, total_ct = 0, s1_used_ct = 0, cum_think_tok = 0;
        int total_cached_pt = 0;
        bool has_cached_pt = false;
        int total_reasoning_ct = 0;
        bool has_reasoning_ct = false;
        bool live_sent_any = false;
        bool live_sent_done = false;
        bool live_sent_role = false;
        auto record_pass_usage = [&](const PassResult& p) {
            if (p.prompt_tokens > total_pt) {
                total_pt = p.prompt_tokens;
                /* Reset cached_tokens when updating total_pt so stale cached count from an earlier pass cannot leak. */
                total_cached_pt = p.has_cached_tokens ? p.cached_tokens : 0;
                has_cached_pt = p.has_cached_tokens;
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
        bool backend_uses_reasoning_field = false;
        int    eff_deer_min_think      = cfg.deer_min_think_tok;
        double eff_deer_conf_thr       = cfg.deer_conf_thr;
        double eff_deer_eat_max_ent    = cfg.deer_eat_max_entropy;
        int    eff_deer_max_probes     = cfg.deer_max_probes;
        bool   deer_router_resolved    = false;
        int    deer_router_last_tok    = -1000;
        int    deer_router_checks      = 0;
        std::string acc_reasoning;
        std::string final_content, final_reasoning, final_tool_calls;
        std::string final_fr = "stop";
        std::string err_msg;

        std::function<bool(const std::string&)> live_cb = nullptr;
        if (live_passthrough_sse) {
            live_cb = [&](const std::string& raw_data) -> bool {
                if (client_disconnected.load(std::memory_order_acquire)) return false;
                if (raw_data != "[DONE]" && !client_include_usage) {
                    std::string chs_raw, usage_raw;
                    if (json_find_top_key(raw_data, "choices", &chs_raw) &&
                        json_find_top_key(raw_data, "usage", &usage_raw)) {
                        const std::string chs_t = trim_ws(chs_raw);
                        if (chs_t.size() >= 2 && chs_t.front() == '[' && chs_t.back() == ']' &&
                            json_array_elements(chs_t).empty()) {
                            return true; /* suppress synthetic usage-only chunk */
                        }
                    }
                }
                std::lock_guard<std::mutex> lk(write_mu);
                if (!live_sent_role && !multi_choice && raw_data != "[DONE]") {
                    bool chunk_has_role = false;
                    std::string chs_raw;
                    if (json_find_top_key(raw_data, "choices", &chs_raw)) {
                        auto chs = json_array_elements(chs_raw);
                        if (!chs.empty()) {
                            std::string d_raw, r_val;
                            if (json_find_top_key(chs[0], "delta", &d_raw) &&
                                json_get_string(d_raw, "role", &r_val) && !r_val.empty()) {
                                chunk_has_role = true;
                            }
                        }
                    }
                    if (!chunk_has_role && !live_sent_any) {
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
                    live_sent_role = true;
                }
                std::string out_data = (raw_data == "[DONE]")
                    ? raw_data
                    : rewrite_sse_loop_guard_finish_reason(raw_data);
                std::string frame = "data: " + out_data + "\n\n";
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
            const int rem_budget = (max_tokens >= 0) ? (max_tokens - total_ct) : -1;
            const int s1_rem_by_think = (s1_cap_total >= 0) ? (s1_cap_total - s1_used_ct) : -1;
            const int s1_rem_by_reserve = (s1_cap_total >= 0 && max_tokens >= 0)
                ? ((max_tokens - cfg.s1_min_answer_tokens) - total_ct)
                : -1;
            const int think_abort = (s1_cap_total >= 0)
                ? ((max_tokens >= 0) ? std::min(s1_rem_by_think, s1_rem_by_reserve) : s1_rem_by_think)
                : -1;
            const bool s1_budget_exhausted = (s1_cap_total >= 0 && think_abort <= 0);
            PassResult pr;
            if (s1_budget_exhausted) {
                /* s1 thinking budget or minimum answer reserve already hit/exceeded on a prior pass
                 * (e.g. rejected DEER probe or SpecDec overshoot): force immediate wrap-up instead of
                 * starting another thinking pass or disabling s1. */
                pr.ok = true;
                pr.abort_reason = "s1_think_cap";
            } else {
                /* Enqueue per-request GPU policy immediately before each upstream pass. */
                uint32_t pass_req_tag = 0u;
                if (!enqueue_gpu_policy(dec, gpu_base_master, cfg.preserve_base_policy, &pass_req_tag) &&
                    has_live_ctrl && !cfg.live_ctrl_path.empty()) {
                    err_msg = "failed to update live_ctrl.bin GPU policy";
                    break;
                }

                const bool allow_deepconf = allow_deepconf_req &&
                                            deepconf_rewinds_used < cfg.deepconf_max_rewinds &&
                                            (rem_budget < 0 || rem_budget >= 2500);
                /* Total-think-token upper bound: prior cum_think_tok + remaining pass budget above 2500 floor! */
                const int dc_max_abort = (rem_budget >= 0) ? (cum_think_tok + std::max(0, rem_budget - 2500)) : -1;
                const bool allow_deer = allow_deer_req && deer_probes_used < eff_deer_max_probes;
                const bool pass_start_in_think = !acc_reasoning.empty();

                std::function<void(int, int*)> deer_route_cb = nullptr;
                if (cfg.deer_router.enabled && !cfg.live_telem_path.empty() && !deer_router_resolved &&
                    pass_req_tag != 0u && acc_reasoning.empty()) {
                    deer_route_cb = [&](int cur_think_tok, int* min_think_io) {
                        if (deer_router_resolved) return;
                        if (deer_router_checks >= 10) return;
                        if ((cur_think_tok - deer_router_last_tok) < 64) return;
                        deer_router_last_tok = cur_think_tok;
                        ++deer_router_checks;
                        float p_last[v4::kProjDim]{};
                        if (lookup_prompt_p_last_by_tag(cfg.live_telem_path, pass_req_tag, p_last)) {
                            DeerRouteDecision dr = eval_deer_router(cfg.deer_router, p_last);
                            eff_deer_min_think   = dr.min_think_tok;
                            eff_deer_conf_thr    = dr.conf_thr;
                            eff_deer_eat_max_ent = dr.eat_max_entropy;
                            eff_deer_max_probes  = dr.max_probes;
                            if (min_think_io) *min_think_io = dr.min_think_tok;
                            deer_router_resolved = true;
                            std::lock_guard<std::mutex> slk(stats_mu);
                            if (dr.tier == 0) stats.deer_routed_fast_total += 1;
                            else if (dr.tier == 1) stats.deer_routed_med_total += 1;
                            else stats.deer_routed_deep_total += 1;
                        } else if (deer_router_checks == 10) {
                            std::lock_guard<std::mutex> slk(stats_mu);
                            stats.deer_routed_miss_total += 1;
                        }
                    };
                }

                std::string up_body = build_upstream_body(
                    model, messages_raw, acc_reasoning, tools_raw,
                    temperature, top_p, top_k, seed, has_seed,
                    rem_budget, reasoning_effort, want_lp, cfg.top_logprobs, response_format_raw, &extra
                );
                pr = stream_upstream_pass(
                    cfg.backend_host, cfg.backend_port, up_body, cfg.upstream_timeout_sec,
                    think_abort, allow_deer, eff_deer_min_think, cum_think_tok,
                    &client_disconnected, &stop_flag,
                    allow_deepconf ? &dc_cfg : nullptr, dc_max_abort,
                    live_cb, pass_start_in_think, backend_uses_reasoning_field,
                    deer_route_cb
                );
                if (!pr.ok) {
                    err_msg = pr.error;
                    break;
                }
                if (pr.saw_reasoning_field) backend_uses_reasoning_field = true;
                record_pass_usage(pr);
                int step_ct = pr.completion_tokens > 0 ? pr.completion_tokens : (pr.think_tok_est + pr.ans_tok_est);
                total_ct += step_ct;
                s1_used_ct += step_ct;
                cum_think_tok += pr.think_tok_est;
            }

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

            if (pr.abort_reason == "deer_probe" && deer_probes_used < eff_deer_max_probes &&
                (max_tokens < 0 || (max_tokens - total_ct) >= 1024)) {
                ++deer_probes_used;
                { std::lock_guard<std::mutex> lk(stats_mu); stats.deer_probes_total += 1; }
                acc_reasoning = snap_to_line_boundary(acc_reasoning + pr.reasoning);
                std::string probe_rc = acc_reasoning + (has_tools
                    ? "\nI have enough to give the final answer or call the next tool now."
                    : "\nI have enough to give the final answer now.");
                int probe_mt = (max_tokens < 0) ? cfg.deer_probe_max_tokens
                                                : std::min(cfg.deer_probe_max_tokens, std::max(1, max_tokens - total_ct));
                if (!enqueue_gpu_policy(dec, gpu_base_master, cfg.preserve_base_policy) &&
                    has_live_ctrl && !cfg.live_ctrl_path.empty()) {
                    err_msg = "failed to update live_ctrl.bin GPU policy";
                    break;
                }
                std::string p_body = build_upstream_body(
                    model, messages_raw, probe_rc, tools_raw,
                    temperature, top_p, top_k, seed, has_seed,
                    probe_mt, reasoning_effort, true, cfg.top_logprobs, response_format_raw, &extra,
                    /*force_close_think=*/true
                );
                PassResult pres = stream_upstream_pass(
                    cfg.backend_host, cfg.backend_port, p_body, cfg.upstream_timeout_sec,
                    -1, false, 0, cum_think_tok, &client_disconnected, &stop_flag,
                    nullptr, -1, nullptr, /*start_in_think=*/true, backend_uses_reasoning_field
                );
                if (pres.ok) {
                    if (pres.saw_reasoning_field) backend_uses_reasoning_field = true;
                    record_pass_usage(pres);
                }
                int pct = pres.completion_tokens > 0 ? pres.completion_tokens : (pres.think_tok_est + pres.ans_tok_est);
                total_ct += pct;
                /* Do NOT charge rejected DEER probe answer tokens against s1_used_ct thinking budget! */
                std::string extra_rc, p_ans;
                if (pres.think_closed_by_filter || pres.saw_reasoning_field) {
                    p_ans = pres.content;
                } else {
                    std::tie(extra_rc, p_ans) = split_think_close(pres.content);
                }
                auto [p_conf, eat_ent] = compute_conf_and_eat_entropy(pres.ans_logprobs);
                bool eat_ok = (!cfg.cost_aware_deer_eat) || (eat_ent <= eff_deer_eat_max_ent);
                /* Require non-empty answer content (with no unclosed thinking tag) OR valid JSON tool_calls. */
                bool clean_ans = (pres.finish_reason == "stop") &&
                                 !trim_ws(p_ans).empty() && !has_unclosed_think_tag(p_ans);
                bool clean_tc  = has_tools && (pres.finish_reason == "tool_calls") &&
                                 !pres.tool_calls_raw.empty() &&
                                 all_tool_call_args_valid_json(pres.tool_calls_raw);
                if (pres.ok && (clean_ans || clean_tc) &&
                    p_conf >= eff_deer_conf_thr && eat_ok) {
                    { std::lock_guard<std::mutex> lk(stats_mu); stats.deer_accepted_total += 1; }
                    final_tool_calls = pres.tool_calls_raw;
                    final_content    = strip_leaked_tool_xml(p_ans, final_tool_calls);
                    final_reasoning  = acc_reasoning + (pres.reasoning.empty() ? "" : "\n" + pres.reasoning)
                                                     + (extra_rc.empty() ? "" : "\n" + extra_rc);
                    final_fr         = pres.finish_reason;
                    break;
                }
                acc_reasoning += "\n";
                continue;
            }

            if (pr.abort_reason == "s1_think_cap" || pr.abort_reason == "deepconf_collapse" ||
                pr.abort_reason == "deer_probe") {
                const bool is_dc_fallback = (pr.abort_reason == "deepconf_collapse");
                std::string best_r;
                if (is_dc_fallback) {
                    if (!pr.safe_reasoning.empty()) best_r = acc_reasoning + pr.safe_reasoning;
                    else if (!acc_reasoning.empty()) best_r = acc_reasoning;
                    else best_r = pr.reasoning;
                } else {
                    best_r = acc_reasoning + pr.reasoning;
                }
                acc_reasoning = snap_to_line_boundary(best_r);
                if (max_tokens >= 0 && (max_tokens - total_ct) < 32) {
                    final_reasoning = acc_reasoning;
                    final_fr        = "length";
                    break;
                }
                if (pr.abort_reason == "s1_think_cap") {
                    std::lock_guard<std::mutex> lk(stats_mu);
                    stats.s1_forced_total += 1;
                }
                std::string forced_rc = acc_reasoning + (has_tools
                    ? "\nI have reached my thinking budget and must conclude immediately with the complete, exact final answer or tool call."
                    : "\nI have reached my thinking budget and must conclude immediately with the complete, exact final answer.");
                int cont_mt = (max_tokens < 0) ? -1 : std::max(32, max_tokens - total_ct);
                if (client_disconnected.load(std::memory_order_acquire) ||
                    stop_flag.load(std::memory_order_acquire)) {
                    err_msg = "request cancelled";
                    break;
                }
                if (!enqueue_gpu_policy(dec, gpu_base_master, cfg.preserve_base_policy) &&
                    has_live_ctrl && !cfg.live_ctrl_path.empty()) {
                    err_msg = "failed to update live_ctrl.bin GPU policy";
                    break;
                }
                std::string c_body = build_upstream_body(
                    model, messages_raw, forced_rc, tools_raw,
                    temperature, top_p, top_k, seed, has_seed,
                    cont_mt, reasoning_effort, false, cfg.top_logprobs, response_format_raw, &extra,
                    /*force_close_think=*/true
                );
                PassResult cres = stream_upstream_pass(
                    cfg.backend_host, cfg.backend_port, c_body, cfg.upstream_timeout_sec,
                    -1, false, 0, cum_think_tok, &client_disconnected, &stop_flag,
                    nullptr, -1, nullptr, /*start_in_think=*/true, backend_uses_reasoning_field
                );
                if (!cres.ok) {
                    err_msg = cres.error;
                    break;
                }
                if (cres.saw_reasoning_field) backend_uses_reasoning_field = true;
                record_pass_usage(cres);
                int cct = cres.completion_tokens > 0 ? cres.completion_tokens : (cres.think_tok_est + cres.ans_tok_est);
                total_ct += cct;
                std::string extra_rc, c_ans;
                if (cres.think_closed_by_filter || cres.saw_reasoning_field) {
                    c_ans = cres.content;
                } else {
                    std::tie(extra_rc, c_ans) = split_think_close(cres.content);
                }
                final_tool_calls = cres.tool_calls_raw;
                final_content    = strip_leaked_tool_xml(c_ans, final_tool_calls);
                final_reasoning  = forced_rc + (cres.reasoning.empty() ? "" : "\n" + cres.reasoning)
                                             + (extra_rc.empty() ? "" : "\n" + extra_rc);
                final_fr         = (cres.finish_reason == "loop_guard") ? "length" : cres.finish_reason;
                break;
            }

            /* Normal completion */
            if (deer_probes_used > 0 || deepconf_rewinds_used > 0) {
                std::string extra_rc, c_ans;
                if (pr.think_closed_by_filter || pr.saw_reasoning_field) {
                    c_ans = pr.content;
                } else {
                    std::tie(extra_rc, c_ans) = split_think_close(pr.content);
                }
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
                if (!enqueue_gpu_policy(dec) && has_live_ctrl && !cfg.live_ctrl_path.empty()) {
                    err_msg = "failed to update live_ctrl.bin GPU policy";
                } else {
                    std::string rep_body = build_upstream_body(
                        model, messages_raw, forced_rc, tools_raw,
                        temperature, top_p, top_k, seed, has_seed,
                        rep_mt, reasoning_effort, false, cfg.top_logprobs, response_format_raw, &extra
                    );
                    PassResult rres = stream_upstream_pass(
                        cfg.backend_host, cfg.backend_port, rep_body, cfg.upstream_timeout_sec,
                        -1, false, 0, cum_think_tok, &client_disconnected, &stop_flag,
                        nullptr, -1, nullptr, /*start_in_think=*/true, backend_uses_reasoning_field
                    );
                    if (rres.ok) {
                        if (rres.saw_reasoning_field) backend_uses_reasoning_field = true;
                        record_pass_usage(rres);
                        int rct = rres.completion_tokens > 0 ? rres.completion_tokens
                                                             : (rres.think_tok_est + rres.ans_tok_est);
                        total_ct += rct;
                        std::string extra_rc, c_ans;
                        if (rres.think_closed_by_filter || rres.saw_reasoning_field) {
                            c_ans = rres.content;
                        } else {
                            std::tie(extra_rc, c_ans) = split_think_close(rres.content);
                        }
                        if (!trim_ws(c_ans).empty() && !has_unclosed_think_tag(c_ans)) {
                            final_content   = c_ans;
                            final_reasoning = forced_rc + (rres.reasoning.empty() ? "" : "\n" + rres.reasoning)
                                                        + (extra_rc.empty() ? "" : "\n" + extra_rc);
                            if (!rres.tool_calls_raw.empty()) final_tool_calls = rres.tool_calls_raw;
                            final_fr = (rres.finish_reason == "loop_guard") ? "length" : rres.finish_reason;
                        }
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
                    if (!enqueue_gpu_policy(dec) && has_live_ctrl && !cfg.live_ctrl_path.empty()) {
                        err_msg = "failed to update live_ctrl.bin GPU policy";
                    } else {
                        std::string rep_body = build_upstream_body(
                            model, rep_msgs, "", tools_raw,
                            temperature, top_p, top_k, seed, has_seed,
                            rep_mt, reasoning_effort, false, cfg.top_logprobs, response_format_raw, &extra
                        );
                        PassResult rres = stream_upstream_pass(
                            cfg.backend_host, cfg.backend_port, rep_body, cfg.upstream_timeout_sec,
                            -1, false, 0, cum_think_tok, &client_disconnected, &stop_flag
                        );
                        if (rres.ok) {
                            record_pass_usage(rres);
                            int rct = rres.completion_tokens > 0 ? rres.completion_tokens
                                                                 : (rres.think_tok_est + rres.ans_tok_est);
                            total_ct += rct;
                            std::string cand = rres.content;
                            std::string extra_rc_b;
                            if (!is_json_valid_for_req(cand, nullptr) && !rres.saw_reasoning_field) {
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
            if (!err_msg.empty() && !client_disconnected.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(write_mu);
                std::string sse_err = "data: {\"error\":{\"message\":\"" + json_escape(err_msg) +
                                      "\",\"type\":\"upstream_error\"}}\n\n";
                if (!live_sent_done) sse_err += "data: [DONE]\n\n";
                send_all(cfd, sse_err.data(), sse_err.size());
            } else if (!live_sent_done && !client_disconnected.load(std::memory_order_acquire)) {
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
        emit_sse_delta("{}", final_fr.c_str(), false);
        if (client_include_usage && !client_disconnected.load(std::memory_order_acquire)) {
            std::ostringstream uos;
            uos << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\",\"created\":" << now_ts
                << ",\"model\":\"" << json_escape(model) << "\",\"choices\":[],\"usage\":";
            append_usage_json(uos);
            uos << "}\n\n";
            std::string us = uos.str();
            std::lock_guard<std::mutex> lk(write_mu);
            send_all(cfd, us.data(), us.size());
        }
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

    struct addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags    = AI_PASSIVE;
    const std::string port_s = std::to_string(cfg.listen_port);
    const char* host_c = cfg.listen_host.empty() ? "127.0.0.1" : cfg.listen_host.c_str();
    struct addrinfo* res = nullptr;
    if (::getaddrinfo(host_c, port_s.c_str(), &hints, &res) != 0 || !res) {
        if (err) *err = "getaddrinfo() failed on " + cfg.listen_host + ":" + port_s;
        return false;
    }

    int fd = -1;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, 64) == 0) {
            break;
        }
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) {
        if (err) *err = "bind/listen failed on " + cfg.listen_host + ":" + port_s;
        return false;
    }

    int bound_p = cfg.listen_port;
    struct sockaddr_storage bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound), &blen) == 0) {
        if (bound.ss_family == AF_INET) {
            bound_p = static_cast<int>(ntohs(reinterpret_cast<struct sockaddr_in*>(&bound)->sin_port));
        } else if (bound.ss_family == AF_INET6) {
            bound_p = static_cast<int>(ntohs(reinterpret_cast<struct sockaddr_in6*>(&bound)->sin6_port));
        }
    }
    impl_->port = bound_p;
    impl_->listen_fd.store(fd, std::memory_order_release);
    impl_->stop_flag.store(false, std::memory_order_release);

    impl_->accept_thr = std::thread([this]() {
        while (!impl_->stop_flag.load(std::memory_order_acquire)) {
            const int lfd = impl_->listen_fd.load(std::memory_order_acquire);
            if (lfd < 0) break;
            struct pollfd pfd{};
            pfd.fd     = lfd;
            pfd.events = POLLIN;
            int rc = ::poll(&pfd, 1, 150);
            if (rc <= 0) continue;
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) continue;
            bool overloaded = false;
            {
                std::lock_guard<std::mutex> lk(impl_->workers_mu);
                if (impl_->active_workers >= Impl::kMaxConcurrentWorkers) {
                    overloaded = true;
                } else {
                    ++impl_->active_workers;
                }
            }
            if (overloaded) {
                struct timeval tv{};
                tv.tv_sec = 2;
                ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
                impl_->send_json(cfd, 503, "{\"error\":\"gateway concurrency limit reached\"}");
                ::close(cfd);
                continue;
            }
            try {
                std::thread([this, cfd]() {
                    impl_->handle_client(cfd);
                    {
                        std::lock_guard<std::mutex> lk(impl_->workers_mu);
                        --impl_->active_workers;
                        impl_->workers_cv.notify_all();
                    }
                }).detach();
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(impl_->workers_mu);
                    --impl_->active_workers;
                    impl_->workers_cv.notify_all();
                }
                ::close(cfd);
            }
        }
    });
    return true;
}

void V7LiveGateway::stop() {
    if (!impl_) return;
    impl_->stop_flag.store(true, std::memory_order_release);
    const int lfd = impl_->listen_fd.load(std::memory_order_acquire);
    if (lfd >= 0) {
        ::shutdown(lfd, SHUT_RDWR);
    }
    if (impl_->accept_thr.joinable()) impl_->accept_thr.join();
    const int close_fd = impl_->listen_fd.exchange(-1, std::memory_order_acq_rel);
    if (close_fd >= 0) {
        ::close(close_fd);
    }
    /* Wait for all in-flight worker threads to drain cleanly before impl_ destruction. */
    std::unique_lock<std::mutex> lk(impl_->workers_mu);
    impl_->workers_cv.wait(lk, [&]() { return impl_->active_workers == 0; });
    impl_->port = 0;
}

bool V7LiveGateway::running() const {
    return impl_ && impl_->listen_fd.load(std::memory_order_acquire) >= 0 &&
           !impl_->stop_flag.load(std::memory_order_acquire);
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
