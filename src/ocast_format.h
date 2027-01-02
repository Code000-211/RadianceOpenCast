/* ocast_format.h -- Standalone `.ocast` v1 single-file binary format & policy loader.
 *
 * Binary layout (all integers little-endian):
 *   Header (64 B, <8sIIQQQIIQQ):
 *     magic[8]             = "OCAST\0\0\0"
 *     version              = 1 (u32)
 *     flags                = bit0: low_rank, bit1: mp_gates, bit2: multi_profile (u32)
 *     policy_offset        = 64 (u64)
 *     policy_size          = byte length of embedded UTF-8 policy JSON (u64)
 *     tensor_table_offset  = align256(64 + policy_size) (u64)
 *     tensor_count         = M (u32)
 *     reserved             = 0 (u32)
 *     payload_offset       = align256(tensor_table_offset + M * 64) (u64)
 *     total_payload_bytes  = byte length of tensor payload region (u64)
 *   Tensor Directory (M * 64 B, <28sBBH4IQQ):
 *     name[28]             = NUL-padded ASCII tensor name (<= 27 chars)
 *     dtype                = 0: F32, 1: F16, 2: BF16 (u8)
 *     ndim                 = 1..4 (u8)
 *     pad                  = 0 (u16)
 *     dims[4]              = C-contiguous outer-to-inner shape, unused = 0 (u32[4])
 *     data_offset          = absolute file offset, 256-B aligned, >= payload_offset (u64)
 *     byte_size            = exact byte size of tensor data (u64)
 *   Trailer (32 B at EOF):
 *     raw SHA-256 of file[0 : file_size - 32]
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ocast {

inline constexpr uint32_t kFormatVersion    = 1;
inline constexpr uint32_t kFormatVersionV2  = 2;
inline constexpr uint32_t kFlagLowRank      = 1u << 0;
inline constexpr uint32_t kFlagMpGates      = 1u << 1;
inline constexpr uint32_t kFlagMultiProfile = 1u << 2;
inline constexpr uint32_t kFlagV2Ext        = 1u << 3;
inline constexpr uint32_t kFlagV64Ext       = 1u << 4;
inline constexpr uint32_t kFlagV65MlRouter  = 1u << 5;

enum class Dtype : uint8_t {
    F32  = 0,
    F16  = 1,
    BF16 = 2,
};

struct TensorEntry {
    std::string name;
    Dtype       dtype       = Dtype::F32;
    uint8_t     ndim        = 0;
    uint32_t    dims[4]     = { 0, 0, 0, 0 };
    uint64_t    data_offset = 0;
    uint64_t    byte_size   = 0;

    uint64_t numel() const {
        if (ndim < 1 || ndim > 4) return 0;
        uint64_t n = 1;
        for (uint8_t i = 0; i < ndim; ++i) n *= dims[i];
        return n;
    }
};

struct ProfilePolicy {
    std::string name;
    int32_t     profile_id          = 0;
    bool        skip_answer         = false;
    bool        skip_think_steering = false;
    bool        safety_only         = false;
    float       alpha_scale         = 1.0f;
    bool        has_think_exit      = false;
    int32_t     te_min_think_tokens = 2048;
    int32_t     te_max_think_tokens = 0;
};

struct ThinkExitPolicy {
    bool    enabled               = false;
    int32_t min_think_tokens      = 256;
    int32_t max_think_tokens      = 0;
    int32_t pid_gate_index        = 0;
    float   pid_threshold         = 1.35f;
    float   pid_full              = 1.40f;
    int32_t ramp_tokens           = 256;
    int32_t reserve_output_tokens = 4096;
    float   bias_start            = 3.0f;
    float   bias_max              = 22.0f;
    int32_t think_close_token_id  = -1;
};

struct ThinkExitRoutePolicy {
    int32_t max_think_tokens      = 0;
    int32_t min_think_tokens      = 256;
    int32_t reserve_output_tokens = 4096;
    float   pid_threshold         = 1.35f;
    float   pid_full              = 1.40f;
};

struct TempAlphaScalingPolicy {
    bool  enabled   = false;
    float slope     = 0.42f;
    float min_scale = 0.45f;

    float compute(float req_temperature) const {
        if (!enabled || req_temperature <= 0.0f) return 1.0f;
        const float raw = 1.0f - slope * req_temperature;
        return raw < min_scale ? min_scale : (raw > 1.0f ? 1.0f : raw);
    }
};

struct EntropyBackoffPolicy {
    bool  enabled   = false;
    float h_lo      = 1.2f;
    float h_hi      = 3.0f;
    float min_scale = 0.35f;
    float ema_decay = 0.7f;

    float compute(float ema_h) const {
        if (!enabled || ema_h <= h_lo) return 1.0f;
        const float span = (h_hi - h_lo) > 1e-4f ? (h_hi - h_lo) : 1e-4f;
        const float raw = 1.0f - (ema_h - h_lo) / span;
        return raw < min_scale ? min_scale : (raw > 1.0f ? 1.0f : raw);
    }
};

inline float ocast_compute_entropy_backoff(float ema_h, const EntropyBackoffPolicy& p) {
    return p.compute(ema_h);
}

struct MultiStreamTtcPolicy {
    bool                     enabled                   = false;
    std::string              mode                      = "synthesize";
    std::vector<std::string> routes;
    int32_t                  n_streams                 = 3;
    std::vector<float>       branch_temperatures;
    int32_t                  max_synthesis_tokens      = 18432;
    int32_t                  trigger_think_tokens      = 0;
    int32_t                  math_trigger_think_tokens = 0;
    bool                     diverse_branches          = false;
    bool                     edge_case_synthesis       = false;
    float                    synth_temperature         = 0.0f;
    int32_t                  synth_think_tail_chars    = 0;
    bool                     canonical_fast_exit       = true;
    bool                     pin_parent_route          = true;
    bool                     deepconf_rank             = true;
    float                    deepconf_min_ratio        = 0.72f;
    bool                     deepconf_majority_exit    = true;
    bool                     code_syntax_filter        = true;
    bool                     differential_synthesis    = true;

    void sanitize() {
        if (n_streams < 1) n_streams = 1;
        if (n_streams > 8) n_streams = 8;
        if (max_synthesis_tokens < 256) max_synthesis_tokens = 256;
        if (max_synthesis_tokens > 65536) max_synthesis_tokens = 65536;
        if (trigger_think_tokens < 0) trigger_think_tokens = 0;
        if (trigger_think_tokens > 32768) trigger_think_tokens = 32768;
        if (math_trigger_think_tokens < 0) math_trigger_think_tokens = 0;
        if (math_trigger_think_tokens > 32768) math_trigger_think_tokens = 32768;
        if (synth_temperature < 0.0f) synth_temperature = 0.0f;
        if (synth_temperature > 2.0f) synth_temperature = 2.0f;
        if (synth_think_tail_chars < 0) synth_think_tail_chars = 0;
        if (synth_think_tail_chars > 16384) synth_think_tail_chars = 16384;
        if (deepconf_min_ratio < 0.0f) deepconf_min_ratio = 0.0f;
        if (deepconf_min_ratio > 1.0f) deepconf_min_ratio = 1.0f;
    }

    bool route_enabled(const std::string& route_name) const {
        if (!enabled || n_streams <= 1 || route_name.empty()) return false;
        for (const auto& r : routes) {
            if (r == route_name) return true;
        }
        return false;
    }

    bool matches_route(const std::string& route_name) const {
        return route_enabled(route_name);
    }

    float branch_temp(int32_t idx, float fallback) const {
        if (idx >= 0 && (size_t)idx < branch_temperatures.size())
            return branch_temperatures[(size_t)idx];
        return branch_temperatures.empty() ? fallback : branch_temperatures.back();
    }
};

struct TokenGatePolicy {
    std::string name;
    int32_t     gate_layer      = -1;
    int32_t     layer_first     = 0;
    int32_t     layer_last      = -1;
    float       tau_lo          = 0.5f;
    float       tau_hi          = 0.8f;
    float       scale           = 1.0f;
    float       sign            = 1.0f;
    int32_t     phase_mask      = 7;
    std::string inject_mode     = "geodesic_cosine_clamp";
    float       target_cos      = 0.15f;
    float       target_proj     = 0.0f;
    bool        has_target_cos  = false;
    bool        has_target_proj = false;
    bool        has_pid         = false;
    float       pid_kp          = 1.0f;
    float       pid_ki          = 0.0f;
    float       pid_kd          = 0.0f;
    float       pid_gamma       = 0.0f;
    float       pid_i_max       = 0.0f;
    /* v6.4 out-of-tree conditional probe, rollback-exact EMA + hysteresis, guards & inhibition. */
    bool                         cond_probe         = false;
    bool                         require_cond_latch = false;
    float                        ema_alpha          = 0.0f;
    bool                         has_hysteresis     = false;
    float                        hyst_tau_on        = 0.0f;
    float                        hyst_tau_off       = 0.0f;
    uint32_t                     guard_suspend_mask = 0;
    std::map<std::string, float> inhibit_by_name;
};

struct MlRouterPolicy {
    bool    enabled                 = false;
    bool    has_enabled_field       = false;
    int32_t d_proj                  = 0;     /* bottleneck PCA dim per view [1..64] */
    int32_t d_hid                   = 0;     /* Layer-1 SiLU hidden dim [1..128] */
    int32_t ctx_samples             = 16;    /* prefill context tokens pooled [1..16] */
    float   mlp_scale               = 1.0f;  /* residual MLP logit multiplier */
    int32_t soft_topk               = 1;     /* 1 = top-1, 2 = top-2 orthogonal soft blend */
    float   soft_temp               = 1.0f;  /* softmax temperature for top-2 blend */
    float   soft_min_prob           = 0.22f; /* min secondary prob p2 to activate blend */
    float   min_active_score        = 0.0f;  /* score floor replacing tie-abstention when soft_topk>=2 */
    bool    has_min_active_score    = false;
    bool    has_val_head            = false;
    float   val_bias                = 0.0f;
    float   unstarve_hard_threshold = 0.0f;  /* >0: unstarve <think> & penalize short routes when q_hard >= thresh */
    float   short_route_penalty     = 1.5f;  /* logit penalty per (q_hard - thresh) on short-budget routes */
    float   ttc_min_difficulty      = 0.0f;  /* >0: gateway skips 3-stream TTC when q_hard < ttc_min_difficulty */
    int32_t early_layer             = -1;    /* >=0: v6.5.1 dual-depth early prefill probe layer (e.g. L14) */
    int32_t early_probe_gate        = -1;    /* >=0: token_gate idx evaluated at early_layer (-1 = auto) */
};

struct BundlePolicy {
    std::string                      mode = "cast";
    std::string                      arch_hint;
    int64_t                          hc = 1;
    bool                             has_explicit_hc = false;
    float                            scale = 1.0f;
    int32_t                          layer_first = 0;
    int32_t                          layer_last  = -1;
    int32_t                          router_layer = -1;
    int32_t                          n_routes     = 0;
    int32_t                          n_experts    = 0;
    int32_t                          ood_rank     = 0;
    float                            ood_max_dist = 0.0f;
    float                            min_margin   = 0.0f;
    int32_t                          low_rank_rank = 0;
    int32_t                          k_protos = 1;
    bool                             use_stream_mean_cos = false;
    float                            tgate_scale = 1.0f;
    int32_t                          tgate_gate_layer  = -1;
    int32_t                          tgate_layer_first = 0;
    int32_t                          tgate_layer_last  = -1;
    std::vector<float>               router_bias;
    std::vector<float>               think_router_bias;   /* v6.4 optional separate think-phase router bias */
    std::vector<int32_t>             route_map;           /* flat [n_routes * 3] */
    std::vector<std::string>         route_names;
    std::vector<float>               expert_alpha;
    std::vector<std::string>         expert_inject_mode;  /* [n_experts] */
    std::vector<std::vector<float>>  expert_target_cos;   /* [n_experts][n_layers] or [n_experts][1] */
    std::vector<uint32_t>            expert_guard_suspend_mask; /* [n_experts] OCAST_GUARD_* bitmask */
    bool                             require_cond_latch = false;
    std::string                      cond_mode          = "or"; /* "or" (default) or "and" */
    std::vector<float>               gate_inhibit_matrix;       /* optional flat [G * G] */
    std::vector<TokenGatePolicy>     token_gates;
    std::string                      default_profile         = "quality";
    std::string                      auto_tools_profile      = "agentic-safe";
    std::string                      auto_low_effort_profile = "fast";
    std::map<std::string, ProfilePolicy>        profiles;
    ThinkExitPolicy                             think_exit;
    std::map<std::string, ThinkExitPolicy>      think_exit_by_effort;
    std::map<std::string, ThinkExitRoutePolicy> think_exit_by_route;
    TempAlphaScalingPolicy                      temp_alpha_scaling;
    EntropyBackoffPolicy                        entropy_backoff;
    MultiStreamTtcPolicy                        multi_stream_ttc;
    MlRouterPolicy                              ml_router;

    std::string route_name_at(int32_t route_idx) const {
        if (route_idx < 0 || (size_t)route_idx >= route_names.size()) return {};
        return route_names[(size_t)route_idx];
    }

    const ProfilePolicy* resolve_profile(const std::string& explicit_name,
                                         bool has_tools,
                                         const std::string& reasoning_effort) const;

    const ThinkExitPolicy* resolve_think_exit_effort(const std::string& effort) const {
        if (effort.empty()) return nullptr;
        std::string key = effort;
        for (char& c : key) {
            if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        }
        const auto it = think_exit_by_effort.find(key);
        return (it == think_exit_by_effort.end()) ? nullptr : &it->second;
    }

    const ThinkExitRoutePolicy* resolve_think_exit_route(const std::string& route_name) const {
        const auto it = think_exit_by_route.find(route_name);
        return (it == think_exit_by_route.end()) ? nullptr : &it->second;
    }

    /* Multi-Band layer scheduling helpers (exact parity with Radiance HcProject::declare). */
    void resolve_gate_bounds(int32_t gate_idx, int32_t* out_first, int32_t* out_last) const;
    int32_t gate_mask_for_layer(int32_t lid) const;
    bool cast_active_for_layer(int32_t lid) const;
    /* op_kind: 1=hc_cast_add, 3=hc_token_gate_add, 4=hc_cast_tgate_add. */
    std::vector<int32_t> scheduled_layers_for_op(int op_kind) const;

    /* v6.4 conditional probe, EMA/hysteresis, and cross-gate inhibition helpers. */
    uint32_t           cond_probe_gate_mask() const;
    uint32_t           require_cond_gate_mask() const;
    bool               any_gate_ema_or_hysteresis() const;
    std::vector<float> resolved_gate_inhibit_matrix() const;
};

struct BundleFile {
    uint32_t                      version             = 0;
    uint32_t                      flags               = 0;
    uint64_t                      policy_offset       = 0;
    uint64_t                      policy_size         = 0;
    uint64_t                      tensor_table_offset = 0;
    uint64_t                      payload_offset      = 0;
    uint64_t                      total_payload_bytes = 0;
    std::string                   policy_json;
    BundlePolicy                  policy;
    std::vector<TensorEntry>      tensors;
    std::map<std::string, size_t> index;
    std::vector<uint8_t>          raw;

    const TensorEntry* find(const std::string& name) const {
        const auto it = index.find(name);
        return (it == index.end()) ? nullptr : &tensors[it->second];
    }
};

/* Self-contained FIPS 180-4 SHA-256 (zero external library dependency). */
void sha256(const uint8_t* data, size_t len, uint8_t out[32]);

/* True when buffer starts with 8-byte "OCAST\0\0\0" magic. */
bool has_magic(const uint8_t* data, size_t len);

/* Validate SHA-256 trailer, header, alignments, tensor directory, and embedded policy JSON.
 * Returns 0 on success, negative on error. */
int parse_bytes(std::vector<uint8_t> bytes, const std::string& label,
                BundleFile* out, std::string* err);

/* Load `.ocast` file from disk and validate via parse_bytes. Returns 0 on success. */
int load_file(const std::string& path, BundleFile* out, std::string* err);

/* Decode tensor payload into contiguous F32 vector and check every element is finite. */
int read_tensor_f32(const BundleFile& f, const TensorEntry& t,
                    std::vector<float>* out, std::string* err);

/* Pack v6.5 ML router tensors & short-route difficulty penalties into contiguous F32 table. */
bool pack_ml_router_table(const BundleFile& bf, int64_t hn, std::vector<float>* out_tbl,
                          int32_t* out_d_proj, int32_t* out_d_hid, bool* out_has_val);
bool pack_early_router_table(const BundleFile& bf, int64_t hn, int32_t expected_dp,
                             std::vector<float>* out_tbl);

}  /* namespace ocast */
