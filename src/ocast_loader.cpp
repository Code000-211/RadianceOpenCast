/* ocast_loader.cpp -- Standalone `.ocast` v1 single-file loader, FIPS 180-4 SHA-256 verifier,
 * and zero-dependency embedded policy JSON parser. */
#include "ocast_format.h"
#include "ocast_telemetry.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sys/stat.h>

namespace ocast {
namespace {

inline uint16_t rd_u16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
inline uint32_t rd_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
inline uint64_t rd_u64(const uint8_t* p) {
    return (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32);
}
inline uint64_t align256(uint64_t v) { return (v + 255ull) & ~255ull; }
inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

inline std::string to_lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            uint32_t m = frac;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t bits = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

/* Minimal zero-dependency JSON DOM for parsing embedded `.ocast` policy JSON. */
struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

struct JParser {
    const char* s = nullptr;
    size_t n = 0;
    size_t i = 0;
    int depth = 0;

    void ws() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }
    bool parse_str(std::string* out) {
        if (i >= n || s[i] != '"') return false;
        ++i;
        out->clear();
        while (i < n) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= n) return false;
                char e = s[i++];
                switch (e) {
                    case '"': case '\\': case '/': out->push_back(e); break;
                    case 'b': out->push_back('\b'); break;
                    case 'f': out->push_back('\f'); break;
                    case 'n': out->push_back('\n'); break;
                    case 'r': out->push_back('\r'); break;
                    case 't': out->push_back('\t'); break;
                    case 'u': {
                        if (i + 4 > n) return false;
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            unsigned char ch = (unsigned char)s[i + k];
                            cp <<= 4;
                            if (ch >= '0' && ch <= '9') cp |= (uint32_t)(ch - '0');
                            else if (ch >= 'a' && ch <= 'f') cp |= (uint32_t)(ch - 'a' + 10);
                            else if (ch >= 'A' && ch <= 'F') cp |= (uint32_t)(ch - 'A' + 10);
                            else return false;
                        }
                        i += 4;
                        if (cp < 0x80u) {
                            out->push_back((char)cp);
                        } else if (cp < 0x800u) {
                            out->push_back((char)(0xC0u | (cp >> 6)));
                            out->push_back((char)(0x80u | (cp & 0x3Fu)));
                        } else {
                            out->push_back((char)(0xE0u | (cp >> 12)));
                            out->push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                            out->push_back((char)(0x80u | (cp & 0x3Fu)));
                        }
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
    bool parse_val(JVal* out) {
        ws();
        if (i >= n || depth > 64) return false;
        char c = s[i];
        if (c == '"') {
            out->type = JVal::Str;
            return parse_str(&out->str);
        }
        if (c == '{') {
            out->type = JVal::Obj;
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
                JVal v;
                if (!parse_val(&v)) return false;
                out->obj[std::move(k)] = std::move(v);
                ws();
                if (i < n && s[i] == ',') { ++i; continue; }
                if (i < n && s[i] == '}') { ++i; --depth; return true; }
                return false;
            }
        }
        if (c == '[') {
            out->type = JVal::Arr;
            ++i; ++depth;
            ws();
            if (i < n && s[i] == ']') { ++i; --depth; return true; }
            while (true) {
                JVal v;
                if (!parse_val(&v)) return false;
                out->arr.push_back(std::move(v));
                ws();
                if (i < n && s[i] == ',') { ++i; continue; }
                if (i < n && s[i] == ']') { ++i; --depth; return true; }
                return false;
            }
        }
        if (i + 4 <= n && std::memcmp(s + i, "true", 4) == 0) {
            out->type = JVal::Bool; out->b = true; i += 4; return true;
        }
        if (i + 5 <= n && std::memcmp(s + i, "false", 5) == 0) {
            out->type = JVal::Bool; out->b = false; i += 5; return true;
        }
        if (i + 4 <= n && std::memcmp(s + i, "null", 4) == 0) {
            out->type = JVal::Null; i += 4; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const size_t start = i;
            size_t p = i;
            if (s[p] == '-') ++p;
            if (p >= n || s[p] < '0' || s[p] > '9') return false;
            /* Reject C/C++ hex floats (0x...) that strtod accepts but RFC 8259 forbids. */
            if (s[p] == '0' && p + 1 < n && (s[p + 1] == 'x' || s[p + 1] == 'X')) return false;
            char* endp = nullptr;
            double v = std::strtod(s + start, &endp);
            if (!endp || endp == s + start || (size_t)(endp - s) > n || !std::isfinite(v))
                return false;
            out->type = JVal::Num;
            out->num = v;
            i = (size_t)(endp - s);
            return true;
        }
        return false;
    }
};

bool parse_policy_json(const std::string& text, BundlePolicy* out, std::string* err) {
    JParser p{ text.data(), text.size(), 0, 0 };
    JVal root;
    if (!p.parse_val(&root) || root.type != JVal::Obj) {
        if (err) *err = "ocast: invalid embedded policy JSON";
        return false;
    }
    p.ws();
    if (p.i != p.n) {
        if (err) *err = "ocast: trailing characters after policy JSON";
        return false;
    }

    auto bad = [&](const std::string& msg) {
        if (err) *err = "ocast: " + msg;
        return false;
    };
    auto to_f32 = [](double d, float* dst) -> bool {
        if (!std::isfinite(d)) return false;
        const float f = (float)d;
        if (!std::isfinite(f)) return false;
        *dst = f;
        return true;
    };
    auto json_to_i64 = [](double d, int64_t* dst) -> bool {
        if (!std::isfinite(d) || d < -9007199254740992.0 || d > 9007199254740992.0) return false;
        *dst = (int64_t)d;
        return true;
    };
    auto json_to_i32 = [](double d, int32_t* dst) -> bool {
        if (!std::isfinite(d) ||
            d < (double)std::numeric_limits<int32_t>::min() ||
            d > (double)std::numeric_limits<int32_t>::max())
            return false;
        *dst = (int32_t)d;
        return true;
    };
    auto parse_guard_mask = [&](const JVal& jv, uint32_t* out_mask) -> bool {
        if (jv.type == JVal::Num) {
            if (!std::isfinite(jv.num) || jv.num < 0.0 || jv.num > 4294967295.0) return false;
            *out_mask = (uint32_t)jv.num;
            return true;
        }
        if (jv.type == JVal::Arr) {
            uint32_t m = 0;
            for (const JVal& item : jv.arr) {
                if (item.type == JVal::Num) {
                    if (!std::isfinite(item.num) || item.num < 0.0 || item.num > 31.0) return false;
                    m |= (1u << (uint32_t)item.num);
                } else if (item.type == JVal::Str) {
                    const std::string k = to_lower(item.str);
                    if (k == "has_tools" || k == "tools") m |= OCAST_GUARD_HAS_TOOLS;
                    else if (k == "has_grammar" || k == "grammar" || k == "json_schema")
                        m |= OCAST_GUARD_HAS_GRAMMAR;
                    else if (k == "turn_multi" || k == "multi_turn") m |= OCAST_GUARD_TURN_MULTI;
                    else if (k == "turn_tool_result" || k == "has_tool_result")
                        m |= OCAST_GUARD_TURN_TOOL_RESULT;
                    else if (k == "turn_tool_error" || k == "has_tool_error")
                        m |= OCAST_GUARD_TURN_TOOL_ERROR;
                    else if (k == "turn_boundary" || k == "user_turn_boundary")
                        m |= OCAST_GUARD_TURN_BOUNDARY;
                    else if (k == "force_close_hint") m |= OCAST_GUARD_FORCE_CLOSE_HINT;
                    else return false;
                } else {
                    return false;
                }
            }
            *out_mask = m;
            return true;
        }
        return false;
    };

    if (const JVal* v = root.get("mode"); v && v->type == JVal::Str) out->mode = v->str;
    if (const JVal* v = root.get("arch_hint"); v && v->type == JVal::Str) out->arch_hint = v->str;
    if (const JVal* v = root.get("hc"); v && v->type == JVal::Num) {
        int64_t hc = 0;
        if (!json_to_i64(v->num, &hc) || hc < 1 || hc > 64)
            return bad("policy hc out of range [1, 64]");
        out->hc = hc;
        out->has_explicit_hc = true;
    }
    if (const JVal* v = root.get("scale"); v && v->type == JVal::Num) {
        if (!to_f32(v->num, &out->scale)) return bad("non-finite policy scale");
    }
    if (const JVal* lr = root.get("layer_range"); lr && lr->type == JVal::Arr && lr->arr.size() == 2 &&
        lr->arr[0].type == JVal::Num && lr->arr[1].type == JVal::Num) {
        int32_t lo = 0, hi = 0;
        if (!json_to_i32(lr->arr[0].num, &lo) || !json_to_i32(lr->arr[1].num, &hi) ||
            lo < 0 || hi > 1024 || lo > hi)
            return bad("policy layer_range out of bounds [0, 1024] or lo > hi");
        out->layer_first = lo;
        out->layer_last  = hi;
    }
    if (const JVal* cj = root.get("cast"); cj && cj->type == JVal::Obj) {
        if (const JVal* v = cj->get("router_layer"); v && v->type == JVal::Num) {
            if (!json_to_i32(v->num, &out->router_layer))
                return bad("policy cast.router_layer out of int32 range");
        }
        if (const JVal* v = cj->get("n_routes"); v && v->type == JVal::Num) {
            int32_t nr = 0;
            if (!json_to_i32(v->num, &nr) || nr < 0 || nr > 16)
                return bad("policy cast.n_routes out of range [0, 16]");
            out->n_routes = nr;
        }
        if (const JVal* v = cj->get("n_experts"); v && v->type == JVal::Num) {
            int32_t ne = 0;
            if (!json_to_i32(v->num, &ne) || ne < 0 || ne > 16)
                return bad("policy cast.n_experts out of range [0, 16]");
            out->n_experts = ne;
        }
        if (const JVal* v = cj->get("ood_rank"); v && v->type == JVal::Num) {
            int32_t orank = 0;
            if (!json_to_i32(v->num, &orank) || orank < 0 || orank > 256)
                return bad("policy cast.ood_rank out of range [0, 256]");
            out->ood_rank = orank;
        }
        if (const JVal* v = cj->get("ood_max_dist"); v && v->type == JVal::Num) {
            if (!to_f32(v->num, &out->ood_max_dist)) return bad("non-finite cast.ood_max_dist");
        }
        if (const JVal* v = cj->get("min_margin"); v && v->type == JVal::Num) {
            if (!to_f32(v->num, &out->min_margin)) return bad("non-finite cast.min_margin");
        }
        if (const JVal* r = cj->get("low_rank_rank"); r && r->type == JVal::Num) {
            int32_t lrr = 0;
            if (!json_to_i32(r->num, &lrr) || lrr < 0 || lrr > 8)
                return bad("policy cast.low_rank_rank out of range [0, 8]");
            out->low_rank_rank = lrr;
        }
        if (const JVal* rb = cj->get("router_bias"); rb && rb->type == JVal::Arr) {
            for (const JVal& x : rb->arr) {
                if (x.type == JVal::Num) {
                    float fv = 0.0f;
                    if (!to_f32(x.num, &fv)) return bad("non-finite cast.router_bias");
                    out->router_bias.push_back(fv);
                }
            }
        }
        if (const JVal* trb = cj->get("think_router_bias"); trb && trb->type == JVal::Arr) {
            for (const JVal& x : trb->arr) {
                if (x.type == JVal::Num) {
                    float fv = 0.0f;
                    if (!to_f32(x.num, &fv)) return bad("non-finite cast.think_router_bias");
                    out->think_router_bias.push_back(fv);
                }
            }
        }
        if (const JVal* rcl = cj->get("require_cond_latch"); rcl && rcl->type == JVal::Bool)
            out->require_cond_latch = rcl->b;
        if (const JVal* cm = cj->get("cond_mode"); cm && cm->type == JVal::Str) {
            const std::string m = to_lower(cm->str);
            if (m != "or" && m != "and") return bad("cast.cond_mode must be 'or' or 'and'");
            out->cond_mode = m;
        }
        if (const JVal* egm = cj->get("expert_guard_suspend_mask"); egm && egm->type == JVal::Arr) {
            for (const JVal& x : egm->arr) {
                uint32_t gm = 0;
                if (!parse_guard_mask(x, &gm)) return bad("invalid cast.expert_guard_suspend_mask entry");
                out->expert_guard_suspend_mask.push_back(gm);
            }
        }
        if (const JVal* rm = cj->get("route_map"); rm && rm->type == JVal::Arr) {
            for (const JVal& row : rm->arr) {
                if (row.type == JVal::Arr && row.arr.size() == 3) {
                    for (size_t j = 0; j < 3; ++j) {
                        int32_t eid = -1;
                        if (row.arr[j].type == JVal::Num && !json_to_i32(row.arr[j].num, &eid))
                            return bad("policy cast.route_map entry out of int32 range");
                        out->route_map.push_back(eid);
                    }
                }
            }
        }
        const JVal* ea = cj->get("expert_alpha");
        if (!ea) ea = cj->get("expert_lowrank_alpha");
        if (ea && ea->type == JVal::Arr) {
            for (const JVal& x : ea->arr) {
                if (x.type == JVal::Num) {
                    float fv = 0.0f;
                    if (!to_f32(x.num, &fv)) return bad("non-finite cast.expert_alpha");
                    out->expert_alpha.push_back(fv);
                }
            }
        }
        if (const JVal* em = cj->get("expert_inject_mode"); em && em->type == JVal::Arr) {
            for (const JVal& x : em->arr)
                if (x.type == JVal::Str) out->expert_inject_mode.push_back(x.str);
        }
        if (const JVal* tc = cj->get("expert_target_cos"); tc && tc->type == JVal::Arr) {
            for (const JVal& x : tc->arr) {
                std::vector<float> row;
                if (x.type == JVal::Num) {
                    float fv = 0.0f;
                    if (!to_f32(x.num, &fv)) return bad("non-finite cast.expert_target_cos");
                    row.push_back(fv);
                } else if (x.type == JVal::Arr) {
                    for (const JVal& y : x.arr) {
                        if (y.type == JVal::Num) {
                            float fv = 0.0f;
                            if (!to_f32(y.num, &fv)) return bad("non-finite cast.expert_target_cos");
                            row.push_back(fv);
                        }
                    }
                }
                out->expert_target_cos.push_back(std::move(row));
            }
        }
        if (const JVal* rn = cj->get("route_names"); rn && rn->type == JVal::Arr) {
            for (const JVal& x : rn->arr)
                if (x.type == JVal::Str) out->route_names.push_back(x.str);
        }
        auto parse_think_exit_obj = [&](const JVal* te, ThinkExitPolicy* dst, const char* label) -> bool {
            if (!te || te->type != JVal::Obj || !dst) return true;
            if (const JVal* v = te->get("enabled"); v && v->type == JVal::Bool)
                dst->enabled = v->b;
            if (const JVal* v = te->get("min_think_tokens"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &dst->min_think_tokens))
                    return bad(std::string(label) + ".min_think_tokens out of int32 range");
            }
            if (const JVal* v = te->get("max_think_tokens"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &dst->max_think_tokens))
                    return bad(std::string(label) + ".max_think_tokens out of int32 range");
            }
            if (const JVal* v = te->get("pid_gate_index"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &dst->pid_gate_index))
                    return bad(std::string(label) + ".pid_gate_index out of int32 range");
            }
            if (const JVal* v = te->get("pid_threshold"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &dst->pid_threshold)) return bad(std::string("non-finite ") + label + ".pid_threshold");
            }
            if (const JVal* v = te->get("pid_full"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &dst->pid_full)) return bad(std::string("non-finite ") + label + ".pid_full");
            }
            if (const JVal* v = te->get("ramp_tokens"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &dst->ramp_tokens))
                    return bad(std::string(label) + ".ramp_tokens out of int32 range");
            }
            if (const JVal* v = te->get("reserve_output_tokens"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &dst->reserve_output_tokens))
                    return bad(std::string(label) + ".reserve_output_tokens out of int32 range");
            }
            if (const JVal* v = te->get("bias_start"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &dst->bias_start)) return bad(std::string("non-finite ") + label + ".bias_start");
            }
            if (const JVal* v = te->get("bias_max"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &dst->bias_max)) return bad(std::string("non-finite ") + label + ".bias_max");
            }
            if (const JVal* v = te->get("think_close_token_id"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &dst->think_close_token_id))
                    return bad(std::string(label) + ".think_close_token_id out of int32 range");
            }
            return true;
        };
        if (const JVal* te = cj->get("think_exit"); te && te->type == JVal::Obj) {
            if (!parse_think_exit_obj(te, &out->think_exit, "cast.think_exit")) return false;
        }
        if (const JVal* tebe = cj->get("think_exit_by_effort"); tebe && tebe->type == JVal::Obj) {
            for (const auto& kv : tebe->obj) {
                if (kv.second.type != JVal::Obj) continue;
                ThinkExitPolicy ep = out->think_exit;
                const std::string key = to_lower(kv.first);
                const std::string lbl = "cast.think_exit_by_effort." + kv.first;
                if (!parse_think_exit_obj(&kv.second, &ep, lbl.c_str())) return false;
                out->think_exit_by_effort[key] = ep;
            }
        }
        if (const JVal* tebr = cj->get("think_exit_by_route"); tebr && tebr->type == JVal::Obj) {
            for (const auto& kv : tebr->obj) {
                if (kv.second.type != JVal::Obj) continue;
                ThinkExitRoutePolicy tp;
                tp.min_think_tokens      = out->think_exit.min_think_tokens;
                tp.max_think_tokens      = out->think_exit.max_think_tokens;
                tp.reserve_output_tokens = out->think_exit.reserve_output_tokens;
                tp.pid_threshold         = out->think_exit.pid_threshold;
                tp.pid_full              = out->think_exit.pid_full;
                if (const JVal* v = kv.second.get("max_think_tokens"); v && v->type == JVal::Num) {
                    if (!json_to_i32(v->num, &tp.max_think_tokens))
                        return bad("cast.think_exit_by_route." + kv.first + ".max_think_tokens out of int32 range");
                }
                if (const JVal* v = kv.second.get("min_think_tokens"); v && v->type == JVal::Num) {
                    if (!json_to_i32(v->num, &tp.min_think_tokens))
                        return bad("cast.think_exit_by_route." + kv.first + ".min_think_tokens out of int32 range");
                }
                if (const JVal* v = kv.second.get("reserve_output_tokens"); v && v->type == JVal::Num) {
                    if (!json_to_i32(v->num, &tp.reserve_output_tokens))
                        return bad("cast.think_exit_by_route." + kv.first + ".reserve_output_tokens out of int32 range");
                }
                if (const JVal* v = kv.second.get("pid_threshold"); v && v->type == JVal::Num) {
                    if (!to_f32(v->num, &tp.pid_threshold))
                        return bad("non-finite cast.think_exit_by_route." + kv.first + ".pid_threshold");
                }
                if (const JVal* v = kv.second.get("pid_full"); v && v->type == JVal::Num) {
                    if (!to_f32(v->num, &tp.pid_full))
                        return bad("non-finite cast.think_exit_by_route." + kv.first + ".pid_full");
                }
                out->think_exit_by_route[kv.first] = tp;
            }
        }
        auto parse_tas = [&](const JVal* tas) -> bool {
            if (!tas || tas->type != JVal::Obj) return true;
            if (const JVal* v = tas->get("enabled"); v && v->type == JVal::Bool)
                out->temp_alpha_scaling.enabled = v->b;
            if (const JVal* v = tas->get("slope"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &out->temp_alpha_scaling.slope))
                    return bad("non-finite temp_alpha_scaling.slope");
            }
            if (const JVal* v = tas->get("min_scale"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &out->temp_alpha_scaling.min_scale))
                    return bad("non-finite temp_alpha_scaling.min_scale");
            }
            return true;
        };
        auto parse_eb = [&](const JVal* eb) -> bool {
            if (!eb || eb->type != JVal::Obj) return true;
            if (const JVal* v = eb->get("enabled"); v && v->type == JVal::Bool)
                out->entropy_backoff.enabled = v->b;
            if (const JVal* v = eb->get("h_lo"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &out->entropy_backoff.h_lo))
                    return bad("non-finite entropy_backoff.h_lo");
            }
            if (const JVal* v = eb->get("h_hi"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &out->entropy_backoff.h_hi))
                    return bad("non-finite entropy_backoff.h_hi");
            }
            if (const JVal* v = eb->get("min_scale"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &out->entropy_backoff.min_scale))
                    return bad("non-finite entropy_backoff.min_scale");
            }
            if (const JVal* v = eb->get("ema_decay"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &out->entropy_backoff.ema_decay))
                    return bad("non-finite entropy_backoff.ema_decay");
            }
            return true;
        };
        if (!parse_tas(cj->get("temp_alpha_scaling"))) return false;
        if (!parse_eb(cj->get("entropy_backoff"))) return false;
        if (const JVal* mlr = cj->get("ml_router"); mlr && mlr->type == JVal::Obj) {
            auto& mr = out->ml_router;
            if (const JVal* v = mlr->get("enabled"); v && v->type == JVal::Bool) {
                mr.enabled = v->b;
                mr.has_enabled_field = true;
            } else {
                mr.enabled = true;
            }
            if (const JVal* v = mlr->get("d_proj"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &mr.d_proj) || mr.d_proj < 0 || mr.d_proj > 64)
                    return bad("cast.ml_router.d_proj out of range [0, 64]");
            }
            if (const JVal* v = mlr->get("d_hid"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &mr.d_hid) || mr.d_hid < 0 || mr.d_hid > 128)
                    return bad("cast.ml_router.d_hid out of range [0, 128]");
            }
            if (const JVal* v = mlr->get("ctx_samples"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &mr.ctx_samples))
                    return bad("cast.ml_router.ctx_samples out of int32 range");
                if (mr.ctx_samples < 1) mr.ctx_samples = 1;
                if (mr.ctx_samples > 16) mr.ctx_samples = 16;
            }
            if (const JVal* v = mlr->get("mlp_scale"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &mr.mlp_scale)) return bad("non-finite cast.ml_router.mlp_scale");
            }
            if (const JVal* v = mlr->get("soft_topk"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &mr.soft_topk))
                    return bad("cast.ml_router.soft_topk out of int32 range");
                if (mr.soft_topk < 1) mr.soft_topk = 1;
                if (mr.soft_topk > 2) mr.soft_topk = 2;
            }
            if (const JVal* v = mlr->get("soft_temp"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &mr.soft_temp) || mr.soft_temp <= 0.0f)
                    return bad("cast.ml_router.soft_temp must be > 0");
            }
            if (const JVal* v = mlr->get("soft_min_prob"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &mr.soft_min_prob) || mr.soft_min_prob < 0.0f || mr.soft_min_prob > 1.0f)
                    return bad("cast.ml_router.soft_min_prob out of range [0, 1]");
            }
            if (const JVal* v = mlr->get("min_active_score"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &mr.min_active_score)) return bad("non-finite cast.ml_router.min_active_score");
                mr.has_min_active_score = true;
            }
            if (const JVal* v = mlr->get("has_val_head"); v && v->type == JVal::Bool)
                mr.has_val_head = v->b;
            if (const JVal* v = mlr->get("val_bias"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &mr.val_bias)) return bad("non-finite cast.ml_router.val_bias");
            }
            if (const JVal* v = mlr->get("unstarve_hard_threshold"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &mr.unstarve_hard_threshold) || mr.unstarve_hard_threshold < 0.0f ||
                    mr.unstarve_hard_threshold > 1.0f)
                    return bad("cast.ml_router.unstarve_hard_threshold out of range [0, 1]");
            }
            if (const JVal* v = mlr->get("short_route_penalty"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &mr.short_route_penalty) || mr.short_route_penalty < 0.0f)
                    return bad("cast.ml_router.short_route_penalty must be >= 0");
            }
            if (const JVal* v = mlr->get("ttc_min_difficulty"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &mr.ttc_min_difficulty) || mr.ttc_min_difficulty < 0.0f ||
                    mr.ttc_min_difficulty > 1.0f)
                    return bad("cast.ml_router.ttc_min_difficulty out of range [0, 1]");
            }
            if (const JVal* v = mlr->get("early_layer"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &mr.early_layer) || mr.early_layer < -1 || mr.early_layer >= 256)
                    return bad("cast.ml_router.early_layer out of range [-1, 255]");
            }
            if (const JVal* v = mlr->get("early_probe_gate"); v && v->type == JVal::Num) {
                if (!json_to_i32(v->num, &mr.early_probe_gate) ||
                    mr.early_probe_gate < -1 || mr.early_probe_gate >= 8)
                    return bad("cast.ml_router.early_probe_gate out of range [-1, 7]");
            }
        }
    }
    auto parse_ttc_obj = [&](const JVal* ttc) -> bool {
        if (!ttc || ttc->type != JVal::Obj) return true;
        auto& dst = out->multi_stream_ttc;
        if (const JVal* v = ttc->get("enabled"); v && v->type == JVal::Bool)
            dst.enabled = v->b;
        if (const JVal* v = ttc->get("mode"); v && v->type == JVal::Str)
            dst.mode = v->str;
        if (const JVal* v = ttc->get("n_streams"); v && v->type == JVal::Num) {
            if (!json_to_i32(v->num, &dst.n_streams))
                return bad("multi_stream_ttc.n_streams out of int32 range");
        }
        if (const JVal* v = ttc->get("max_synthesis_tokens"); v && v->type == JVal::Num) {
            if (!json_to_i32(v->num, &dst.max_synthesis_tokens))
                return bad("multi_stream_ttc.max_synthesis_tokens out of int32 range");
        }
        if (const JVal* v = ttc->get("trigger_think_tokens"); v && v->type == JVal::Num) {
            if (!json_to_i32(v->num, &dst.trigger_think_tokens))
                return bad("multi_stream_ttc.trigger_think_tokens out of int32 range");
        }
        if (const JVal* v = ttc->get("math_trigger_think_tokens"); v && v->type == JVal::Num) {
            if (!json_to_i32(v->num, &dst.math_trigger_think_tokens))
                return bad("multi_stream_ttc.math_trigger_think_tokens out of int32 range");
        }
        if (const JVal* v = ttc->get("diverse_branches"); v && v->type == JVal::Bool)
            dst.diverse_branches = v->b;
        if (const JVal* v = ttc->get("edge_case_synthesis"); v && v->type == JVal::Bool)
            dst.edge_case_synthesis = v->b;
        if (const JVal* v = ttc->get("synth_temperature"); v && v->type == JVal::Num) {
            if (!to_f32(v->num, &dst.synth_temperature))
                return bad("non-finite multi_stream_ttc.synth_temperature");
        }
        if (const JVal* v = ttc->get("synth_think_tail_chars"); v && v->type == JVal::Num) {
            if (!json_to_i32(v->num, &dst.synth_think_tail_chars))
                return bad("multi_stream_ttc.synth_think_tail_chars out of int32 range");
        }
        if (const JVal* v = ttc->get("canonical_fast_exit"); v && v->type == JVal::Bool)
            dst.canonical_fast_exit = v->b;
        if (const JVal* v = ttc->get("pin_parent_route"); v && v->type == JVal::Bool)
            dst.pin_parent_route = v->b;
        if (const JVal* v = ttc->get("deepconf_rank"); v && v->type == JVal::Bool)
            dst.deepconf_rank = v->b;
        if (const JVal* v = ttc->get("deepconf_min_ratio"); v && v->type == JVal::Num) {
            if (!to_f32(v->num, &dst.deepconf_min_ratio))
                return bad("non-finite multi_stream_ttc.deepconf_min_ratio");
        }
        if (const JVal* v = ttc->get("deepconf_majority_exit"); v && v->type == JVal::Bool)
            dst.deepconf_majority_exit = v->b;
        if (const JVal* v = ttc->get("code_syntax_filter"); v && v->type == JVal::Bool)
            dst.code_syntax_filter = v->b;
        if (const JVal* v = ttc->get("differential_synthesis"); v && v->type == JVal::Bool)
            dst.differential_synthesis = v->b;
        if (const JVal* rs = ttc->get("routes"); rs && rs->type == JVal::Arr) {
            dst.routes.clear();
            for (const JVal& x : rs->arr)
                if (x.type == JVal::Str) dst.routes.push_back(x.str);
        }
        if (const JVal* bt = ttc->get("branch_temperatures"); bt && bt->type == JVal::Arr) {
            dst.branch_temperatures.clear();
            for (const JVal& x : bt->arr) {
                if (x.type == JVal::Num) {
                    float fv = 0.0f;
                    if (!to_f32(x.num, &fv))
                        return bad("non-finite multi_stream_ttc.branch_temperatures entry");
                    dst.branch_temperatures.push_back(fv);
                }
            }
        }
        dst.sanitize();
        return true;
    };
    if (const JVal* cj = root.get("cast"); cj && cj->type == JVal::Obj) {
        if (!parse_ttc_obj(cj->get("multi_stream_ttc"))) return false;
    }
    if (!parse_ttc_obj(root.get("multi_stream_ttc"))) return false;
    if (const JVal* tas_top = root.get("temp_alpha_scaling"); tas_top && tas_top->type == JVal::Obj) {
        if (const JVal* v = tas_top->get("enabled"); v && v->type == JVal::Bool)
            out->temp_alpha_scaling.enabled = v->b;
        if (const JVal* v = tas_top->get("slope"); v && v->type == JVal::Num) {
            if (!to_f32(v->num, &out->temp_alpha_scaling.slope))
                return bad("non-finite temp_alpha_scaling.slope");
        }
        if (const JVal* v = tas_top->get("min_scale"); v && v->type == JVal::Num) {
            if (!to_f32(v->num, &out->temp_alpha_scaling.min_scale))
                return bad("non-finite temp_alpha_scaling.min_scale");
        }
    }
    if (const JVal* eb_top = root.get("entropy_backoff"); eb_top && eb_top->type == JVal::Obj) {
        if (const JVal* v = eb_top->get("enabled"); v && v->type == JVal::Bool)
            out->entropy_backoff.enabled = v->b;
        if (const JVal* v = eb_top->get("h_lo"); v && v->type == JVal::Num) {
            if (!to_f32(v->num, &out->entropy_backoff.h_lo))
                return bad("non-finite entropy_backoff.h_lo");
        }
        if (const JVal* v = eb_top->get("h_hi"); v && v->type == JVal::Num) {
            if (!to_f32(v->num, &out->entropy_backoff.h_hi))
                return bad("non-finite entropy_backoff.h_hi");
        }
        if (const JVal* v = eb_top->get("min_scale"); v && v->type == JVal::Num) {
            if (!to_f32(v->num, &out->entropy_backoff.min_scale))
                return bad("non-finite entropy_backoff.min_scale");
        }
        if (const JVal* v = eb_top->get("ema_decay"); v && v->type == JVal::Num) {
            if (!to_f32(v->num, &out->entropy_backoff.ema_decay))
                return bad("non-finite entropy_backoff.ema_decay");
        }
    }
    if (const JVal* tg = root.get("token_gates"); tg && tg->type == JVal::Obj) {
        if (const JVal* kp = tg->get("k_protos"); kp && kp->type == JVal::Num) {
            int32_t kv = 0;
            if (!json_to_i32(kp->num, &kv) || kv < 1 || kv > 8)
                return bad("policy token_gates.k_protos out of range [1, 8]");
            out->k_protos = kv;
        }
        if (const JVal* smc = tg->get("use_stream_mean_cos"); smc && smc->type == JVal::Bool)
            out->use_stream_mean_cos = smc->b;
        if (const JVal* sc = tg->get("scale"); sc && sc->type == JVal::Num) {
            if (!to_f32(sc->num, &out->tgate_scale)) return bad("non-finite token_gates.scale");
        }
        if (const JVal* gl = tg->get("gate_layer"); gl && gl->type == JVal::Num) {
            if (!json_to_i32(gl->num, &out->tgate_gate_layer))
                return bad("policy token_gates.gate_layer out of int32 range");
        }
        if (const JVal* tlr = tg->get("layer_range"); tlr && tlr->type == JVal::Arr && tlr->arr.size() == 2) {
            int32_t lo = 0, hi = 0;
            if (tlr->arr[0].type != JVal::Num || tlr->arr[1].type != JVal::Num ||
                !json_to_i32(tlr->arr[0].num, &lo) || !json_to_i32(tlr->arr[1].num, &hi) ||
                lo < 0 || hi > 1024 || lo > hi)
                return bad("policy token_gates.layer_range out of bounds [0, 1024] or lo > hi");
            out->tgate_layer_first = lo;
            out->tgate_layer_last  = hi;
        }
        if (const JVal* cm = tg->get("cond_mode"); cm && cm->type == JVal::Str) {
            const std::string m = to_lower(cm->str);
            if (m != "or" && m != "and") return bad("token_gates.cond_mode must be 'or' or 'and'");
            out->cond_mode = m;
        }
        if (const JVal* im = tg->get("inhibit_matrix"); im && im->type == JVal::Arr) {
            for (const JVal& row : im->arr) {
                if (row.type == JVal::Arr) {
                    for (const JVal& cell : row.arr) {
                        float fv = 0.0f;
                        if (cell.type != JVal::Num || !to_f32(cell.num, &fv) || fv < 0.0f)
                            return bad("invalid token_gates.inhibit_matrix entry");
                        out->gate_inhibit_matrix.push_back(fv);
                    }
                } else if (row.type == JVal::Num) {
                    float fv = 0.0f;
                    if (!to_f32(row.num, &fv) || fv < 0.0f)
                        return bad("invalid token_gates.inhibit_matrix entry");
                    out->gate_inhibit_matrix.push_back(fv);
                } else {
                    return bad("invalid token_gates.inhibit_matrix entry");
                }
            }
        }
        if (const JVal* gs = tg->get("gates"); gs && gs->type == JVal::Arr) {
            for (const JVal& gx : gs->arr) {
                if (gx.type != JVal::Obj) continue;
                if (out->token_gates.size() >= 8)
                    return bad("policy token_gates.gates exceeds maximum of 8");
                TokenGatePolicy gp;
                if (const JVal* v = gx.get("name"); v && v->type == JVal::Str) gp.name = v->str;
                if (const JVal* v = gx.get("gate_layer"); v && v->type == JVal::Num) {
                    if (!json_to_i32(v->num, &gp.gate_layer))
                        return bad("gate gate_layer out of int32 range");
                }
                if (const JVal* lr = gx.get("layer_range"); lr && lr->type == JVal::Arr && lr->arr.size() == 2) {
                    int32_t lo = 0, hi = 0;
                    if (lr->arr[0].type != JVal::Num || lr->arr[1].type != JVal::Num ||
                        !json_to_i32(lr->arr[0].num, &lo) || !json_to_i32(lr->arr[1].num, &hi) ||
                        lo < 0 || hi > 1024 || lo > hi)
                        return bad("gate layer_range out of bounds [0, 1024] or lo > hi");
                    gp.layer_first = lo;
                    gp.layer_last  = hi;
                }
                if (const JVal* v = gx.get("tau_lo"); v && v->type == JVal::Num) {
                    if (!to_f32(v->num, &gp.tau_lo)) return bad("non-finite gate tau_lo");
                }
                if (const JVal* v = gx.get("tau_hi"); v && v->type == JVal::Num) {
                    if (!to_f32(v->num, &gp.tau_hi)) return bad("non-finite gate tau_hi");
                }
                if (const JVal* v = gx.get("scale"); v && v->type == JVal::Num) {
                    if (!to_f32(v->num, &gp.scale)) return bad("non-finite gate scale");
                }
                if (const JVal* v = gx.get("sign"); v && v->type == JVal::Num) {
                    if (!to_f32(v->num, &gp.sign)) return bad("non-finite gate sign");
                }
                if (const JVal* v = gx.get("phase_mask"); v && v->type == JVal::Num) {
                    if (!json_to_i32(v->num, &gp.phase_mask))
                        return bad("gate phase_mask out of int32 range");
                }
                if (const JVal* v = gx.get("inject_mode"); v && v->type == JVal::Str) gp.inject_mode = v->str;
                if (const JVal* v = gx.get("target_cos"); v && v->type == JVal::Num) {
                    if (!to_f32(v->num, &gp.target_cos)) return bad("non-finite gate target_cos");
                    gp.has_target_cos = true;
                }
                if (const JVal* v = gx.get("target_proj"); v && v->type == JVal::Num) {
                    if (!to_f32(v->num, &gp.target_proj)) return bad("non-finite gate target_proj");
                    gp.has_target_proj = true;
                }
                if (const JVal* pj = gx.get("pid"); pj && pj->type == JVal::Obj) {
                    gp.has_pid = true;
                    if (const JVal* v = pj->get("kp"); v && v->type == JVal::Num) {
                        if (!to_f32(v->num, &gp.pid_kp)) return bad("non-finite gate pid.kp");
                    }
                    if (const JVal* v = pj->get("ki"); v && v->type == JVal::Num) {
                        if (!to_f32(v->num, &gp.pid_ki)) return bad("non-finite gate pid.ki");
                    }
                    if (const JVal* v = pj->get("kd"); v && v->type == JVal::Num) {
                        if (!to_f32(v->num, &gp.pid_kd)) return bad("non-finite gate pid.kd");
                    }
                    if (const JVal* v = pj->get("gamma"); v && v->type == JVal::Num) {
                        if (!to_f32(v->num, &gp.pid_gamma)) return bad("non-finite gate pid.gamma");
                    }
                    if (const JVal* v = pj->get("i_max"); v && v->type == JVal::Num) {
                        if (!to_f32(v->num, &gp.pid_i_max)) return bad("non-finite gate pid.i_max");
                    }
                }
                if (const JVal* v = gx.get("cond_probe"); v && v->type == JVal::Bool)
                    gp.cond_probe = v->b;
                if (const JVal* v = gx.get("require_cond_latch"); v && v->type == JVal::Bool)
                    gp.require_cond_latch = v->b;
                if (const JVal* v = gx.get("ema_alpha"); v && v->type == JVal::Num) {
                    if (!to_f32(v->num, &gp.ema_alpha) || gp.ema_alpha < 0.0f || gp.ema_alpha > 1.0f)
                        return bad("gate ema_alpha out of range [0, 1]");
                }
                const JVal* h_on  = gx.get("hyst_tau_on");
                const JVal* h_off = gx.get("hyst_tau_off");
                if (h_on || h_off) {
                    gp.has_hysteresis = true;
                    if (h_on && h_on->type == JVal::Num) {
                        if (!to_f32(h_on->num, &gp.hyst_tau_on)) return bad("non-finite gate hyst_tau_on");
                    }
                    if (h_off && h_off->type == JVal::Num) {
                        if (!to_f32(h_off->num, &gp.hyst_tau_off)) return bad("non-finite gate hyst_tau_off");
                    } else {
                        gp.hyst_tau_off = gp.hyst_tau_on;
                    }
                    if (gp.hyst_tau_off < 0.0f || gp.hyst_tau_on > 1.0f || gp.hyst_tau_off > gp.hyst_tau_on)
                        return bad("gate hysteresis requires 0 <= hyst_tau_off <= hyst_tau_on <= 1");
                }
                if (const JVal* gm = gx.get("guard_suspend_mask"); gm) {
                    if (!parse_guard_mask(*gm, &gp.guard_suspend_mask))
                        return bad("invalid gate guard_suspend_mask");
                }
                if (const JVal* inh = gx.get("inhibit"); inh && inh->type == JVal::Obj) {
                    for (const auto& ikv : inh->obj) {
                        float w = 0.0f;
                        if (ikv.second.type != JVal::Num || !to_f32(ikv.second.num, &w) || w < 0.0f)
                            return bad("invalid gate inhibit weight");
                        gp.inhibit_by_name[ikv.first] = w;
                    }
                }
                out->token_gates.push_back(std::move(gp));
            }
        }
    }
    if (out->ml_router.early_layer >= 0 && out->ml_router.early_probe_gate < 0) {
        for (int32_t g = 0; g < (int32_t)out->token_gates.size(); ++g) {
            const int32_t gl = out->token_gates[(size_t)g].gate_layer >= 0
                                   ? out->token_gates[(size_t)g].gate_layer
                                   : out->tgate_gate_layer;
            if (gl == out->ml_router.early_layer) {
                out->ml_router.early_probe_gate = g;
                break;
            }
        }
    }
    if (const JVal* dp = root.get("default_profile"); dp && dp->type == JVal::Str)
        out->default_profile = dp->str;
    if (const JVal* as = root.get("auto_select"); as && as->type == JVal::Obj) {
        if (const JVal* t = as->get("tools"); t && t->type == JVal::Str)
            out->auto_tools_profile = t->str;
        if (const JVal* l = as->get("low_effort"); l && l->type == JVal::Str)
            out->auto_low_effort_profile = l->str;
        if (const JVal* d = as->get("default"); d && d->type == JVal::Str)
            out->default_profile = d->str;
    }
    if (const JVal* profs = root.get("profiles"); profs && profs->type == JVal::Obj) {
        int32_t next_id = 1;
        for (const auto& kv : profs->obj) {
            if (kv.second.type != JVal::Obj) continue;
            ProfilePolicy pp;
            pp.name       = to_lower(kv.first);
            pp.profile_id = next_id++;
            if (const JVal* v = kv.second.get("skip_answer"); v && v->type == JVal::Bool)
                pp.skip_answer = v->b;
            if (const JVal* v = kv.second.get("answer_steering"); v && v->type == JVal::Bool)
                pp.skip_answer = !v->b;
            if (const JVal* v = kv.second.get("skip_think_steering"); v && v->type == JVal::Bool)
                pp.skip_think_steering = v->b;
            if (const JVal* v = kv.second.get("safety_only"); v && v->type == JVal::Bool && v->b) {
                pp.safety_only         = true;
                pp.skip_answer         = true;
                pp.skip_think_steering = true;
            }
            if (const JVal* v = kv.second.get("alpha_scale"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &pp.alpha_scale)) return bad("non-finite profile alpha_scale");
            } else if (const JVal* v = kv.second.get("scale"); v && v->type == JVal::Num) {
                if (!to_f32(v->num, &pp.alpha_scale)) return bad("non-finite profile scale");
            }
            if (const JVal* te = kv.second.get("think_exit"); te && te->type == JVal::Obj) {
                pp.has_think_exit = true;
                if (const JVal* v = te->get("min_think_tokens"); v && v->type == JVal::Num) {
                    if (!json_to_i32(v->num, &pp.te_min_think_tokens))
                        return bad("profile think_exit.min_think_tokens out of int32 range");
                }
                if (const JVal* v = te->get("max_think_tokens"); v && v->type == JVal::Num) {
                    if (!json_to_i32(v->num, &pp.te_max_think_tokens))
                        return bad("profile think_exit.max_think_tokens out of int32 range");
                }
            }
            out->profiles[pp.name] = std::move(pp);
        }
    }
    return true;
}

static constexpr uint64_t kMaxPolicyBytes = 16ull << 20;
static constexpr uint32_t kMaxTensors     = 4096u;
static constexpr uint64_t kMaxFileBytes   = 2ull << 30;

}  /* namespace */

const ProfilePolicy* BundlePolicy::resolve_profile(const std::string& explicit_name,
                                                   bool has_tools,
                                                   const std::string& reasoning_effort) const {
    if (profiles.empty()) return nullptr;
    if (!explicit_name.empty()) {
        const auto it = profiles.find(to_lower(explicit_name));
        if (it != profiles.end()) return &it->second;
    }
    std::string pick = default_profile;
    if (has_tools) {
        pick = auto_tools_profile;
    } else {
        const std::string lo = to_lower(reasoning_effort);
        if (lo == "minimal" || lo == "low") pick = auto_low_effort_profile;
    }
    if (const auto it = profiles.find(to_lower(pick)); it != profiles.end()) return &it->second;
    if (const auto it = profiles.find(to_lower(default_profile)); it != profiles.end()) return &it->second;
    return nullptr;
}

void BundlePolicy::resolve_gate_bounds(int32_t gate_idx, int32_t* out_first, int32_t* out_last) const {
    if (gate_idx < 0 || gate_idx >= (int32_t)token_gates.size()) {
        *out_first = 0;
        *out_last  = -1;
        return;
    }
    const auto& gp = token_gates[(size_t)gate_idx];
    int32_t gf = gp.layer_first;
    int32_t gl = gp.layer_last;
    if (gl < gf) {
        if (tgate_layer_last >= tgate_layer_first) {
            gf = tgate_layer_first;
            gl = tgate_layer_last;
        } else {
            gf = layer_first;
            gl = layer_last;
        }
    }
    *out_first = gf;
    *out_last  = gl;
}

int32_t BundlePolicy::gate_mask_for_layer(int32_t lid) const {
    int32_t mask = 0;
    const int32_t ng = (int32_t)token_gates.size();
    for (int32_t g = 0; g < ng && g < 8; ++g) {
        int32_t gf = 0, gl = -1;
        resolve_gate_bounds(g, &gf, &gl);
        if (gl >= gf && lid >= gf && lid <= gl) mask |= (1 << g);
    }
    return mask;
}

bool BundlePolicy::cast_active_for_layer(int32_t lid) const {
    return n_routes > 0 && n_experts > 0 &&
           layer_last >= layer_first &&
           lid >= layer_first && lid <= layer_last;
}

std::vector<int32_t> BundlePolicy::scheduled_layers_for_op(int op_kind) const {
    std::vector<int32_t> out;
    int32_t min_lid = 0, max_lid = -1;
    auto expand = [&](int32_t lo, int32_t hi) {
        if (hi < lo) return;
        if (max_lid < min_lid) { min_lid = lo; max_lid = hi; }
        else { min_lid = std::min(min_lid, lo); max_lid = std::max(max_lid, hi); }
    };
    if (n_routes > 0 && n_experts > 0) expand(layer_first, layer_last);
    for (int32_t g = 0; g < (int32_t)token_gates.size(); ++g) {
        int32_t gf = 0, gl = -1;
        resolve_gate_bounds(g, &gf, &gl);
        expand(gf, gl);
    }
    for (int64_t lid64 = std::max<int64_t>(0, min_lid);
         lid64 <= std::min<int64_t>(1024, max_lid); ++lid64) {
        const int32_t lid = (int32_t)lid64;
        const bool has_cast = cast_active_for_layer(lid);
        const bool has_tg   = (gate_mask_for_layer(lid) != 0);
        if (op_kind == 4 && has_cast && has_tg)       out.push_back(lid);
        else if (op_kind == 1 && has_cast && !has_tg) out.push_back(lid);
        else if (op_kind == 3 && !has_cast && has_tg) out.push_back(lid);
    }
    return out;
}

uint32_t BundlePolicy::cond_probe_gate_mask() const {
    uint32_t m = 0;
    for (size_t g = 0; g < token_gates.size() && g < 8; ++g) {
        if (token_gates[g].cond_probe) m |= (1u << (uint32_t)g);
    }
    return m;
}

uint32_t BundlePolicy::require_cond_gate_mask() const {
    uint32_t m = 0;
    for (size_t g = 0; g < token_gates.size() && g < 8; ++g) {
        if (token_gates[g].require_cond_latch) m |= (1u << (uint32_t)g);
    }
    return m;
}

bool BundlePolicy::any_gate_ema_or_hysteresis() const {
    for (const auto& gp : token_gates) {
        if ((gp.ema_alpha > 0.0f && gp.ema_alpha < 1.0f) || gp.has_hysteresis) return true;
    }
    return false;
}

std::vector<float> BundlePolicy::resolved_gate_inhibit_matrix() const {
    const size_t G = token_gates.size();
    if (G == 0) return {};
    std::vector<float> mat(G * G, 0.0f);
    if (gate_inhibit_matrix.size() == G * G) {
        mat = gate_inhibit_matrix;
    }
    for (size_t src = 0; src < G; ++src) {
        for (const auto& kv : token_gates[src].inhibit_by_name) {
            int dst_idx = -1;
            for (size_t d = 0; d < G; ++d) {
                if (token_gates[d].name == kv.first) {
                    dst_idx = (int)d;
                    break;
                }
            }
            if (dst_idx < 0 && !kv.first.empty()) {
                char* endp = nullptr;
                const long parsed = std::strtol(kv.first.c_str(), &endp, 10);
                if (endp && *endp == '\0' && parsed >= 0 && (size_t)parsed < G) {
                    dst_idx = (int)parsed;
                }
            }
            if (dst_idx >= 0 && (size_t)dst_idx != src && kv.second > 0.0f) {
                mat[src * G + (size_t)dst_idx] = kv.second;
            }
        }
    }
    for (size_t i = 0; i < G; ++i) mat[i * G + i] = 0.0f;
    return mat;
}

void sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t H[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    auto compress = [&](const uint8_t blk[64]) {
        uint32_t W[64];
        for (int i = 0; i < 16; ++i) {
            W[i] = ((uint32_t)blk[i * 4 + 0] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
                   ((uint32_t)blk[i * 4 + 2] << 8)  | ((uint32_t)blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(W[i - 15], 7) ^ rotr32(W[i - 15], 18) ^ (W[i - 15] >> 3);
            const uint32_t s1 = rotr32(W[i - 2], 17) ^ rotr32(W[i - 2], 19) ^ (W[i - 2] >> 10);
            W[i] = W[i - 16] + s0 + W[i - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3];
        uint32_t e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1  = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch  = (e & f) ^ ((~e) & g);
            const uint32_t t1  = h + S1 + ch + K[i] + W[i];
            const uint32_t S0  = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2  = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    };

    size_t pos = 0;
    while (pos + 64 <= len) {
        compress(data + pos);
        pos += 64;
    }
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t rem = len - pos;
    if (rem > 0) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    const size_t pad_len = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bit_len = (uint64_t)len * 8ull;
    for (int i = 0; i < 8; ++i)
        tail[pad_len - 1 - i] = (uint8_t)((bit_len >> (i * 8)) & 0xFFu);
    compress(tail);
    if (pad_len == 128) compress(tail + 64);

    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = (uint8_t)((H[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((H[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((H[i] >> 8)  & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(H[i] & 0xFFu);
    }
}

bool has_magic(const uint8_t* data, size_t len) {
    static constexpr uint8_t kMagic[8] = { 'O', 'C', 'A', 'S', 'T', 0, 0, 0 };
    return data && len >= 8 && std::memcmp(data, kMagic, 8) == 0;
}

int parse_bytes(std::vector<uint8_t> bytes, const std::string& label,
                BundleFile* out, std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return -1;
    };
    if (!out) return -1;
    *out = BundleFile{};

    const uint64_t fsz = (uint64_t)bytes.size();
    if (fsz < 64ull + 32ull)
        return fail("ocast " + label + ": file too small");
    if (fsz > kMaxFileBytes)
        return fail("ocast " + label + ": file exceeds 2 GiB limit");
    if (!has_magic(bytes.data(), bytes.size()))
        return fail("ocast " + label + ": invalid magic");

    /* 1. Verify SHA-256 trailer BEFORE reading any header/payload field. */
    uint8_t digest[32];
    sha256(bytes.data(), bytes.size() - 32, digest);
    const uint8_t* trailer = bytes.data() + (bytes.size() - 32);
    uint8_t diff = 0;
    for (int i = 0; i < 32; ++i) diff |= (uint8_t)(digest[i] ^ trailer[i]);
    if (diff != 0)
        return fail("ocast " + label + ": SHA-256 checksum mismatch");

    /* 2. Parse & validate 64-byte header (<8sIIQQQIIQQ). */
    const uint8_t* hdr = bytes.data();
    const uint32_t version             = rd_u32(hdr + 8);
    const uint32_t flags               = rd_u32(hdr + 12);
    const uint64_t policy_offset       = rd_u64(hdr + 16);
    const uint64_t policy_size         = rd_u64(hdr + 24);
    const uint64_t tensor_table_offset = rd_u64(hdr + 32);
    const uint32_t tensor_count        = rd_u32(hdr + 40);
    const uint32_t reserved            = rd_u32(hdr + 44);
    const uint64_t payload_offset      = rd_u64(hdr + 48);
    const uint64_t total_payload_bytes = rd_u64(hdr + 56);

    if (version != kFormatVersion && version != kFormatVersionV2)
        return fail("ocast " + label + ": unsupported version " + std::to_string(version));
    if (reserved != 0)
        return fail("ocast " + label + ": non-zero reserved header field");
    if (policy_offset != 64ull)
        return fail("ocast " + label + ": policy_offset must be 64");
    if (policy_size == 0 || policy_size > kMaxPolicyBytes)
        return fail("ocast " + label + ": invalid policy_size");
    if (tensor_count > kMaxTensors)
        return fail("ocast " + label + ": tensor_count exceeds limit");

    if (tensor_table_offset != align256(64ull + policy_size))
        return fail("ocast " + label + ": tensor_table_offset mismatch");
    const uint64_t tt_bytes = (uint64_t)tensor_count * 64ull;
    if (tensor_table_offset > fsz - 32ull || tt_bytes > (fsz - 32ull) - tensor_table_offset)
        return fail("ocast " + label + ": tensor directory exceeds file bounds");
    if (payload_offset != align256(tensor_table_offset + tt_bytes))
        return fail("ocast " + label + ": payload_offset mismatch");
    if (payload_offset > fsz - 32ull || total_payload_bytes != (fsz - 32ull) - payload_offset)
        return fail("ocast " + label + ": payload bounds do not match file size");

    out->version             = version;
    out->flags               = flags;
    out->policy_offset       = policy_offset;
    out->policy_size         = policy_size;
    out->tensor_table_offset = tensor_table_offset;
    out->payload_offset      = payload_offset;
    out->total_payload_bytes = total_payload_bytes;
    out->policy_json.assign(reinterpret_cast<const char*>(bytes.data() + policy_offset),
                            (size_t)policy_size);
    if (!parse_policy_json(out->policy_json, &out->policy, err))
        return -1;

    /* 3. Parse & validate M * 64-byte Tensor Directory (<28sBBH4IQQ). */
    out->tensors.reserve(tensor_count);
    const uint64_t payload_end = payload_offset + total_payload_bytes;
    for (uint32_t i = 0; i < tensor_count; ++i) {
        const uint8_t* ent = bytes.data() + tensor_table_offset + (uint64_t)i * 64ull;
        size_t nlen = 0;
        while (nlen < 28 && ent[nlen] != 0) {
            if (ent[nlen] < 0x20 || ent[nlen] > 0x7E)
                return fail("ocast " + label + ": non-ASCII tensor name");
            ++nlen;
        }
        if (nlen == 0 || nlen == 28)
            return fail("ocast " + label + ": empty or unterminated tensor name");
        for (size_t z = nlen; z < 28; ++z) {
            if (ent[z] != 0) return fail("ocast " + label + ": non-zero name padding");
        }
        const uint8_t  dt_u8 = ent[28];
        const uint8_t  ndim  = ent[29];
        const uint16_t pad   = rd_u16(ent + 30);
        if (dt_u8 > 2 || ndim < 1 || ndim > 4 || pad != 0)
            return fail("ocast " + label + ": invalid tensor entry metadata");

        TensorEntry te;
        te.name.assign(reinterpret_cast<const char*>(ent), nlen);
        te.dtype = static_cast<Dtype>(dt_u8);
        te.ndim  = ndim;
        uint64_t numel = 1;
        for (int d = 0; d < 4; ++d) {
            te.dims[d] = rd_u32(ent + 32 + d * 4);
            if (d < (int)ndim) {
                if (te.dims[d] == 0 || numel > std::numeric_limits<uint64_t>::max() / te.dims[d])
                    return fail("ocast " + label + ": invalid tensor dims in '" + te.name + "'");
                numel *= te.dims[d];
            } else if (te.dims[d] != 0) {
                return fail("ocast " + label + ": non-zero unused dim in '" + te.name + "'");
            }
        }
        te.data_offset = rd_u64(ent + 48);
        te.byte_size   = rd_u64(ent + 56);
        const uint64_t elem_bytes = (te.dtype == Dtype::F32) ? 4ull : 2ull;
        if (numel > std::numeric_limits<uint64_t>::max() / elem_bytes ||
            te.byte_size != numel * elem_bytes)
            return fail("ocast " + label + ": byte_size mismatch in '" + te.name + "'");
        if ((te.data_offset & 255ull) != 0)
            return fail("ocast " + label + ": unaligned data_offset in '" + te.name + "'");
        if (te.data_offset < payload_offset || te.data_offset > payload_end ||
            te.byte_size > payload_end - te.data_offset)
            return fail("ocast " + label + ": data_offset out of payload bounds in '" + te.name + "'");
        if (out->index.count(te.name))
            return fail("ocast " + label + ": duplicate tensor name '" + te.name + "'");

        out->index[te.name] = out->tensors.size();
        out->tensors.push_back(std::move(te));
    }

    /* 4. Reject overlapping tensor payload intervals (parity with ocast_cli.py verify). */
    if (out->tensors.size() > 1) {
        std::vector<size_t> order(out->tensors.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return out->tensors[a].data_offset < out->tensors[b].data_offset;
        });
        for (size_t k = 1; k < order.size(); ++k) {
            const auto& prev = out->tensors[order[k - 1]];
            const auto& cur  = out->tensors[order[k]];
            if (cur.data_offset < prev.data_offset + prev.byte_size) {
                return fail("ocast " + label + ": overlapping tensor payloads between '" +
                            prev.name + "' and '" + cur.name + "'");
            }
        }
    }

    /* 5. Infer `policy.hc` from tensor shapes for v3-derived bundles whose policy JSON omitted `"hc"`. */
    if (!out->policy.has_explicit_hc) {
        if (const auto* rmu = out->find("router.mu"); rmu && rmu->ndim >= 2) {
            const uint64_t e = rmu->dims[rmu->ndim - 1];
            const uint64_t rows = (e > 0) ? (rmu->numel() / e) : 0;
            if (rows >= 1 && rows <= 64) out->policy.hc = (int64_t)rows;
        } else if (const auto* tmu = out->find("tgate.mu");
                   tmu && tmu->ndim >= 2 && !out->policy.token_gates.empty()) {
            const uint64_t e = tmu->dims[tmu->ndim - 1];
            const uint64_t ng = (uint64_t)out->policy.token_gates.size();
            const uint64_t rows = (e > 0) ? (tmu->numel() / e) : 0;
            if (ng > 0 && rows >= ng && (rows % ng) == 0 && (rows / ng) <= 64) {
                out->policy.hc = (int64_t)(rows / ng);
            }
        }
    }

    out->raw = std::move(bytes);
    return 0;
}

int load_file(const std::string& path, BundleFile* out, std::string* err) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        if (err) *err = "ocast " + path + ": file not found";
        return -1;
    }
    if (st.st_size < 0 || (uint64_t)st.st_size > kMaxFileBytes) {
        if (err) *err = "ocast " + path + ": file size out of bounds";
        return -1;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "ocast " + path + ": failed to open file";
        return -1;
    }
    std::vector<uint8_t> buf((size_t)st.st_size);
    if (!buf.empty() && !ifs.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)buf.size())) {
        if (err) *err = "ocast " + path + ": failed to read file";
        return -1;
    }
    return parse_bytes(std::move(buf), path, out, err);
}

int read_tensor_f32(const BundleFile& f, const TensorEntry& t,
                    std::vector<float>* out, std::string* err) {
    if (!out) return -1;
    const uint64_t n = t.numel();
    if (t.data_offset > f.raw.size() || t.byte_size > f.raw.size() - t.data_offset) {
        if (err) *err = "ocast: tensor '" + t.name + "' exceeds buffer bounds";
        return -1;
    }
    out->resize((size_t)n);
    const uint8_t* src = f.raw.data() + t.data_offset;
    if (t.dtype == Dtype::F32) {
        std::memcpy(out->data(), src, (size_t)t.byte_size);
    } else if (t.dtype == Dtype::F16) {
        for (uint64_t i = 0; i < n; ++i) (*out)[(size_t)i] = fp16_to_f32(rd_u16(src + i * 2));
    } else if (t.dtype == Dtype::BF16) {
        for (uint64_t i = 0; i < n; ++i) (*out)[(size_t)i] = bf16_to_f32(rd_u16(src + i * 2));
    } else {
        if (err) *err = "ocast: unsupported dtype in '" + t.name + "'";
        return -1;
    }
    for (uint64_t i = 0; i < n; ++i) {
        if (!std::isfinite((*out)[(size_t)i])) {
            if (err) *err = "ocast: non-finite element in '" + t.name + "'";
            return -1;
        }
    }
    return 0;
}

bool pack_ml_router_table(const BundleFile& bf, int64_t hn, std::vector<float>* out_tbl,
                          int32_t* out_d_proj, int32_t* out_d_hid, bool* out_has_val) {
    if (!out_tbl || !out_d_proj || !out_d_hid || !out_has_val || hn <= 0) return false;
    out_tbl->clear();
    *out_d_proj  = 0;
    *out_d_hid   = 0;
    *out_has_val = false;
    const BundlePolicy& pol = bf.policy;
    if (pol.n_routes <= 0 || pol.n_routes > 16) return false;
    if (pol.ml_router.has_enabled_field && !pol.ml_router.enabled) return false;
    if (!bf.find("router.mlp_p") && !pol.ml_router.enabled) return false;

    const auto* t_p  = bf.find("router.mlp_p");
    const auto* t_w1 = bf.find("router.mlp_w1");
    const auto* t_b1 = bf.find("router.mlp_b1");
    const auto* t_w2 = bf.find("router.mlp_w2");
    const auto* t_b2 = bf.find("router.mlp_b2");
    if (!t_p || !t_w1 || !t_b1 || !t_w2 || !t_b2) return false;

    std::string err;
    std::vector<float> p_v, w1_v, b1_v, w2_v, b2_v;
    if (read_tensor_f32(bf, *t_p,  &p_v,  &err) != 0 ||
        read_tensor_f32(bf, *t_w1, &w1_v, &err) != 0 ||
        read_tensor_f32(bf, *t_b1, &b1_v, &err) != 0 ||
        read_tensor_f32(bf, *t_w2, &w2_v, &err) != 0 ||
        read_tensor_f32(bf, *t_b2, &b2_v, &err) != 0) {
        return false;
    }
    if (p_v.empty() || (p_v.size() % (size_t)hn) != 0) return false;
    const int32_t dp = (int32_t)(p_v.size() / (size_t)hn);
    const int32_t dh = (int32_t)b1_v.size();
    if (dp < 1 || dp > 64 || dh < 1 || dh > 128) return false;
    if (pol.ml_router.d_proj > 0 && pol.ml_router.d_proj != dp) return false;
    if (pol.ml_router.d_hid  > 0 && pol.ml_router.d_hid  != dh) return false;
    if (w1_v.size() != (size_t)dh * (size_t)(2 * dp)) return false;
    if (w2_v.size() != (size_t)pol.n_routes * (size_t)dh) return false;
    if (b2_v.size() != (size_t)pol.n_routes) return false;

    std::vector<float> val_w((size_t)dh, 0.0f);
    float val_b = pol.ml_router.val_bias;
    bool has_val = false;
    if (const auto* t_vw = bf.find("router.mlp_val_w")) {
        std::vector<float> vw_tmp;
        if (read_tensor_f32(bf, *t_vw, &vw_tmp, &err) == 0 && vw_tmp.size() == (size_t)dh) {
            val_w   = std::move(vw_tmp);
            has_val = true;
        }
    }
    if (const auto* t_vb = bf.find("router.mlp_val_b")) {
        std::vector<float> vb_tmp;
        if (read_tensor_f32(bf, *t_vb, &vb_tmp, &err) == 0 && vb_tmp.size() == 1) {
            val_b = vb_tmp[0];
        }
    }
    if (pol.ml_router.has_val_head && !bf.find("router.mlp_val_w")) {
        has_val = false;
    }

    std::vector<float> short_pen((size_t)pol.n_routes, 0.0f);
    const float pen_base = std::max(0.0f, pol.ml_router.short_route_penalty);
    for (int32_t r = 0; r < pol.n_routes; ++r) {
        const std::string rname = pol.route_name_at(r);
        if (rname == "anti_overthink") {
            short_pen[(size_t)r] = pen_base;
        } else if (const auto* tep = pol.resolve_think_exit_route(rname); tep && tep->max_think_tokens > 0) {
            const float ratio = 1.0f - ((float)tep->max_think_tokens / 12288.0f);
            const float w     = std::max(0.25f, std::min(1.0f, ratio));
            short_pen[(size_t)r] = pen_base * w;
        }
    }

    const size_t total = p_v.size() + w1_v.size() + b1_v.size() + w2_v.size() + b2_v.size() +
                         val_w.size() + 1u + short_pen.size();
    out_tbl->reserve(total);
    out_tbl->insert(out_tbl->end(), p_v.begin(), p_v.end());
    out_tbl->insert(out_tbl->end(), w1_v.begin(), w1_v.end());
    out_tbl->insert(out_tbl->end(), b1_v.begin(), b1_v.end());
    out_tbl->insert(out_tbl->end(), w2_v.begin(), w2_v.end());
    out_tbl->insert(out_tbl->end(), b2_v.begin(), b2_v.end());
    out_tbl->insert(out_tbl->end(), val_w.begin(), val_w.end());
    out_tbl->push_back(val_b);
    out_tbl->insert(out_tbl->end(), short_pen.begin(), short_pen.end());

    *out_d_proj  = dp;
    *out_d_hid   = dh;
    *out_has_val = has_val;
    return true;
}

bool pack_early_router_table(const BundleFile& bf, int64_t hn, int32_t expected_dp,
                             std::vector<float>* out_tbl) {
    if (!out_tbl || hn <= 0 || expected_dp < 1 || expected_dp > 64) return false;
    out_tbl->clear();
    const auto* t_emu = bf.find("router.early_mu");
    const auto* t_ep  = bf.find("router.early_p");
    if (!t_emu || !t_ep) return false;
    std::string err;
    std::vector<float> emu_v, ep_v;
    if (read_tensor_f32(bf, *t_emu, &emu_v, &err) != 0 ||
        read_tensor_f32(bf, *t_ep,  &ep_v,  &err) != 0) {
        return false;
    }
    if (emu_v.size() != (size_t)hn || ep_v.size() != (size_t)expected_dp * (size_t)hn) {
        return false;
    }
    out_tbl->reserve(emu_v.size() + ep_v.size());
    out_tbl->insert(out_tbl->end(), emu_v.begin(), emu_v.end());
    out_tbl->insert(out_tbl->end(), ep_v.begin(), ep_v.end());
    return true;
}

}  /* namespace ocast */
