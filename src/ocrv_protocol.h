/* ocrv_protocol.h -- OpenCAST v7.0 / Protocol v4 binary ABI for `.ocrv` vector packs,
 * 32 KB host-mapped `LiveCtrlBlock` (`live_ctrl.bin`), `LiveTelemBlock` (`live_telem.bin`),
 * and atomic per-request `RequestPolicyQueue[16]` GPU batch isolation.
 *
 * Byte-exact POD layout shared between:
 *   - `opencast_tap.so` (`src/opencast_tap_v4.hip`, Radiance ABI-53 kernel-wrapping GPU plugin)
 *   - `ocast-ttc-proxy` (`src/ocast_v7_gateway.cpp`, zero-dependency C++17 System-1 proxy)
 *   - Python tools (`opencast/studio/protocol.py`)
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace ocast {
namespace v4 {

constexpr int      kMaxDomRoutes  = 4;
constexpr int      kMaxRoutes     = 6;   /* 0..3 domains, 4 = BYPASS, 5 = MANUAL */
constexpr int      kRouteBypass   = 4;
constexpr int      kRouteManual   = 5;
constexpr int      kMaxBanks      = 32;
constexpr uint32_t kMaxLayers     = 512u;
constexpr uint32_t kMaxDim        = 131072u;
constexpr uint32_t kMaxOodRank    = 256u;
constexpr uint64_t kMaxOcrvBytes  = 16ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr int      kMetaDim       = 8;
constexpr int      kProjDim       = 64;
constexpr int      kMaxMlpHid     = 128; /* Shared-memory u_hid[128] bound in opencast_tap_v4.hip */
constexpr int      kNumCounts     = 32;
constexpr int      kNumMidDiag    = 16;
constexpr int      kTotalCounts   = kNumCounts + kNumMidDiag;
constexpr int      kPromptRingCap = 64;
constexpr int      kReqQueueCap   = 16;
constexpr int      kHopfieldProtos = 32; /* Modern Hopfield prototype keys (M <= 32) */

constexpr uint32_t kCtrlMagic     = 0x434C434Fu; /* "OCLC" */
constexpr uint32_t kTelemMagic    = 0x544C434Fu; /* "OCLT" */
constexpr uint32_t kProtoVer      = 4u;

constexpr uint32_t kRouterManual         = 0u;
constexpr uint32_t kRouterPerRoute       = 1u;
constexpr uint32_t kRouterContinuous     = 2u;
constexpr uint32_t kRouterHopfieldEnergy = 3u;

constexpr uint32_t kFlagMasterEnable    = 1u << 0;
constexpr uint32_t kFlagPulseRandom     = 1u << 1;
constexpr uint32_t kFlagLogThinkProj    = 1u << 2;
constexpr uint32_t kFlagResetTelem      = 1u << 3;
constexpr uint32_t kFlagDynamicDecode   = 1u << 4;
constexpr uint32_t kFlagHydraMudecOod   = 1u << 5;
constexpr uint32_t kFlagHydraChunkPi    = 1u << 6;
constexpr uint32_t kFlagHydraDeadzone   = 1u << 7;
constexpr uint32_t kFlagHydraPhaseProbe = 1u << 8;
constexpr uint32_t kFlagHydraMoeRouter  = 1u << 9;
constexpr uint32_t kFlagHydraMoeTap     = 1u << 10;
constexpr uint32_t kFlagHydraVmfGate    = 1u << 11;
constexpr uint32_t kFlagConditionalAbl  = 1u << 12;

constexpr uint32_t kReqFlagMaster    = 1u << 0;
constexpr uint32_t kReqFlagAlphaHead = 1u << 1;
constexpr uint32_t kReqFlagPinExact  = 1u << 2;

struct OcrvHeader {
    char     magic[4];
    uint32_t R;            /* Number of steering banks (e.g. 18) */
    uint32_t L;            /* Number of transformer layers (e.g. 72) */
    uint32_t D;            /* Hidden dim * hc_streams (e.g. 9216) */
    uint32_t router_layer; /* Layer tapped for [THINK] routing (e.g. 22) */
    uint32_t d_proj;       /* Router MLP projection dim (e.g. 36) */
    uint32_t d_hid;        /* Router MLP hidden dim (e.g. 72) */
    uint32_t ood_rank;     /* OOD subspace rank (e.g. 16) */
    float    scales[7];    /* Calibration / router scalars */
};
static_assert(sizeof(OcrvHeader) == 60, "OcrvHeader size mismatch");

struct RoutePolicy {
    float    bank_alpha[kMaxBanks];
    uint32_t ablation_mask;
    float    band_w[3];
    int32_t  cap_decay_start;
    int32_t  cap_decay_end;
    int32_t  gen_start;
    int32_t  gen_full;
    float    floor_w;
    float    rep_cos_thr;
    int32_t  rep_streak_thr;
    float    max_abs_alpha;
};
static_assert(sizeof(RoutePolicy) == 176, "RoutePolicy size mismatch");

struct RequestPolicySlot {
    uint64_t    req_seq;
    uint32_t    flags_override;
    int32_t     hint_route;
    RoutePolicy policy;
};
static_assert(sizeof(RequestPolicySlot) == 192, "RequestPolicySlot size mismatch");

struct LiveCtrlBlock {
    uint32_t magic;
    uint32_t version;
    uint32_t ctrl_seq;
    uint32_t pack_gen;
    uint32_t router_mode;
    uint32_t active_banks;
    uint32_t hc_streams;
    uint32_t flags;
    float    cnp_clamp;
    float    min_active_score;
    float    ood_mult;
    float    soft_temp;
    float    soft_min_prob;
    int32_t  soft_topk;
    uint32_t pulse_seed;
    float    pulse_alpha;

    RoutePolicy policies[kMaxRoutes];

    float    alpha_head_W[kMaxBanks][kProjDim];
    float    alpha_head_b[kMaxBanks];
    float    alpha_head_min[kMaxBanks];
    float    alpha_head_max[kMaxBanks];
    float    alpha_head_blend;
    uint32_t alpha_head_enabled;

    float    meta_head_W[kMetaDim][kProjDim];
    float    meta_head_b[kMetaDim];
    float    meta_head_min[kMetaDim];
    float    meta_head_max[kMetaDim];
    float    meta_head_blend;
    uint32_t meta_head_enabled;
    uint32_t decode_stride;
    float    decode_ema;
    uint32_t active_topk;
    float    refusal_abl_thr;

    uint32_t req_queue_head;
    uint32_t req_queue_mode;
    uint32_t alpha_active_mask;
    uint32_t meta_active_mask;
    float    mid_ood_cos_min;
    float    pi_recur_thr;
    float    pi_vel_thr;
    float    pi_kp;
    float    pi_ki;
    float    deadzone_thr;
    uint32_t min_mid_decode_gen;
    float    moe_bias_scale;
    RequestPolicySlot req_queue[kReqQueueCap];
    /* Modern Hopfield Energy-Based Router (Offset 14992..27436, 12444 bytes, 16B aligned) */
    float    hopfield_K[kHopfieldProtos][kProjDim];
    float    hopfield_V[kMaxBanks][kHopfieldProtos];
    float    hopfield_b[kMaxBanks];
    float    hopfield_beta;
    float    hopfield_energy_thr;
    float    hopfield_energy_temp;
    uint32_t hopfield_n_protos;
    uint32_t hopfield_stock_proto_mask;    // bit m=1 => winner proto m triggers exact latch_stock() on first L22 route
    uint32_t hopfield_suppress_proto_mask; // bit m=1 => winner proto m latches hopfield_suppress_bank_mask for request
    uint32_t hopfield_suppress_bank_mask;  // bit k=1 => exact 0.0 on bank k (initial + mid-decode, no top-k redistribution)
    uint8_t  pad[32768 - (64 + kMaxRoutes * 176 + kMaxBanks * kProjDim * 4 + kMaxBanks * 12 + 8 +
                          kMetaDim * kProjDim * 4 + kMetaDim * 12 + 24 + 48 + kReqQueueCap * 192 +
                          kHopfieldProtos * kProjDim * 4 + kMaxBanks * kHopfieldProtos * 4 + kMaxBanks * 4 + 28)];
};
static_assert(sizeof(LiveCtrlBlock) == 32768, "LiveCtrlBlock size mismatch");

struct PromptLogEntry {
    uint64_t seq_id;
    int32_t  top_route;
    int32_t  second_route;
    float    ood_dist;
    float    route_scores[4];
    float    route_weights[4];
    float    applied_alphas[kMaxBanks];
    float    p_last[kProjDim];
    uint32_t route_gen;
    uint32_t route_diag;
    uint32_t req_tag;
};
static_assert(sizeof(PromptLogEntry) == 448, "PromptLogEntry size mismatch");

struct LiveTelemBlock {
    uint32_t magic;
    uint32_t version;
    uint32_t telem_seq;
    uint32_t ack_ctrl_seq;
    uint32_t ack_pack_gen;
    uint32_t pack_R;
    uint32_t pack_L;
    uint32_t pack_D;
    uint32_t pack_rl;
    uint32_t hc_streams;
    uint32_t swap_status;
    uint32_t prompt_ring_head;
    uint32_t reserved[4];
    uint64_t counts[kNumCounts];
    PromptLogEntry prompts[kPromptRingCap];
    uint64_t mid_diag[kNumMidDiag];
    uint8_t  pad[32768 - (64 + 256 + kPromptRingCap * 448 + kNumMidDiag * 8)];
};
static_assert(sizeof(LiveTelemBlock) == 32768, "LiveTelemBlock size mismatch");

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0u && b > (std::numeric_limits<uint64_t>::max() / a)) return false;
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > (std::numeric_limits<uint64_t>::max() - a)) return false;
    out = a + b;
    return true;
}

inline bool calc_ocrv_payload_floats_checked(const OcrvHeader& h, uint64_t& out) {
    if (h.R == 0 || h.R > static_cast<uint32_t>(kMaxBanks) ||
        h.L == 0 || h.L > kMaxLayers ||
        h.D == 0 || h.D > kMaxDim ||
        h.router_layer >= h.L ||
        h.d_proj == 0 || h.d_proj > static_cast<uint32_t>(kProjDim) ||
        h.d_hid == 0 || h.d_hid > static_cast<uint32_t>(kMaxMlpHid) ||
        h.ood_rank > kMaxOodRank) {
        return false;
    }
    const uint64_t R   = h.R;
    const uint64_t L   = h.L;
    const uint64_t D   = h.D;
    const uint64_t dp  = h.d_proj;
    const uint64_t dh  = h.d_hid;
    const uint64_t ork = h.ood_rank;

    uint64_t t_ork_d = 0, t_r_d = 0, t_dp_d = 0, t_2dp = 0, t_dh_2dp = 0, t_r_dh = 0, t_rl = 0, t_rld = 0;
    if (!checked_mul_u64(ork, D, t_ork_d) ||
        !checked_mul_u64(R, D, t_r_d) ||
        !checked_mul_u64(dp, D, t_dp_d) ||
        !checked_mul_u64(2u, dp, t_2dp) ||
        !checked_mul_u64(dh, t_2dp, t_dh_2dp) ||
        !checked_mul_u64(R, dh, t_r_dh) ||
        !checked_mul_u64(R, L, t_rl) ||
        !checked_mul_u64(t_rl, D, t_rld)) {
        return false;
    }
    uint64_t sum = 0;
    const uint64_t terms[] = {D, D, t_ork_d, t_r_d, R, t_dp_d, t_dh_2dp, dh, t_r_dh, R, t_rld};
    for (uint64_t term : terms) {
        if (!checked_add_u64(sum, term, sum)) return false;
    }
    out = sum;
    return true;
}

inline bool calc_ocrv_file_bytes_checked(const OcrvHeader& h, uint64_t& out) {
    uint64_t nf = 0, pbytes = 0, total = 0;
    if (!calc_ocrv_payload_floats_checked(h, nf)) return false;
    if (!checked_mul_u64(nf, sizeof(float), pbytes)) return false;
    if (!checked_add_u64(sizeof(OcrvHeader), pbytes, total)) return false;
    if (total > kMaxOcrvBytes) return false;
    out = total;
    return true;
}

inline uint64_t calc_ocrv_payload_floats(const OcrvHeader& h) {
    uint64_t nf = 0;
    return calc_ocrv_payload_floats_checked(h, nf) ? nf : 0u;
}

inline uint64_t calc_ocrv_file_bytes(const OcrvHeader& h) {
    uint64_t total = 0;
    return calc_ocrv_file_bytes_checked(h, total) ? total : 0u;
}

inline bool inspect_ocrv_header(
    const std::string& path,
    OcrvHeader* out,
    std::string* err = nullptr,
    bool verify_file_size = false
) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "cannot open OCRV file: " + path;
        return false;
    }
    OcrvHeader h{};
    const size_t n = std::fread(&h, 1, sizeof(OcrvHeader), f);
    std::fclose(f);
    if (n != sizeof(OcrvHeader) || std::memcmp(h.magic, "OCRV", 4) != 0) {
        if (err) *err = "invalid OCRV magic or truncated header: " + path;
        return false;
    }
    uint64_t expected = 0;
    if (!calc_ocrv_file_bytes_checked(h, expected)) {
        if (err) *err = "unsupported or overflowing OCRV geometry in: " + path;
        return false;
    }
    if (verify_file_size) {
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0 || st.st_size < 0) {
            if (err) *err = "cannot stat OCRV file: " + path;
            return false;
        }
        const uint64_t file_bytes = static_cast<uint64_t>(st.st_size);
        if (file_bytes != expected) {
            if (err) {
                *err = "OCRV file size mismatch in " + path + " (got " +
                       std::to_string(file_bytes) + ", expected " + std::to_string(expected) + ")";
            }
            return false;
        }
    }
    if (out) *out = h;
    return true;
}

inline bool load_live_ctrl_file(const std::string& path, LiveCtrlBlock* out, std::string* err = nullptr) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "cannot open LiveCtrlBlock file: " + path;
        return false;
    }
    LiveCtrlBlock blk{};
    const size_t n = std::fread(&blk, 1, sizeof(LiveCtrlBlock), f);
    std::fclose(f);
    if (n != sizeof(LiveCtrlBlock)) {
        if (err) *err = "LiveCtrlBlock file size != 32768 bytes: " + path;
        return false;
    }
    if (blk.magic != kCtrlMagic || blk.version != kProtoVer) {
        if (err) *err = "LiveCtrlBlock magic/version mismatch (expected OCLC v4): " + path;
        return false;
    }
    if (out) *out = blk;
    return true;
}

inline bool load_live_telem_file(const std::string& path, LiveTelemBlock* out, std::string* err = nullptr) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "cannot open LiveTelemBlock file: " + path;
        return false;
    }
    LiveTelemBlock blk{};
    const size_t n = std::fread(&blk, 1, sizeof(LiveTelemBlock), f);
    std::fclose(f);
    if (n != sizeof(LiveTelemBlock)) {
        if (err) *err = "LiveTelemBlock file size != 32768 bytes: " + path;
        return false;
    }
    if (blk.magic != kTelemMagic || blk.version != kProtoVer) {
        if (err) *err = "LiveTelemBlock magic/version mismatch (expected OCLT v4): " + path;
        return false;
    }
    if (out) *out = blk;
    return true;
}

inline bool save_live_ctrl_atomic(const std::string& path, const LiveCtrlBlock& blk, std::string* err = nullptr) {
    static std::atomic<uint64_t> tmp_seq{0};
    const uint64_t seq = tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(::getpid())) + "." + std::to_string(seq);
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        if (err) *err = "cannot open temp file for LiveCtrlBlock write: " + tmp;
        return false;
    }
    const size_t n = std::fwrite(&blk, 1, sizeof(LiveCtrlBlock), f);
    const int flush_rc = std::fflush(f);
    const int close_rc = std::fclose(f);
    if (n != sizeof(LiveCtrlBlock) || flush_rc != 0 || close_rc != 0) {
        std::remove(tmp.c_str());
        if (err) *err = "failed writing 32768 bytes to " + tmp;
        return false;
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        if (err) *err = "atomic rename failed: " + tmp + " -> " + path;
        return false;
    }
    return true;
}

inline uint64_t enqueue_live_ctrl_request(
    LiveCtrlBlock* blk,
    const RoutePolicy& pol,
    bool master_enable,
    bool pin_exact_policy,
    bool allow_alpha_head,
    int32_t hint_route
) {
    uint64_t max_seq = 0;
    for (int i = 0; i < kReqQueueCap; ++i) {
        if (blk->req_queue[i].req_seq > max_seq) max_seq = blk->req_queue[i].req_seq;
    }
    const uint64_t next_seq = max_seq + 1u;
    /* req_queue_head MUST be a monotonically increasing counter (matches GPU `head > tail` & Python protocol.py). */
    const uint32_t idx = blk->req_queue_head % static_cast<uint32_t>(kReqQueueCap);
    uint32_t fov = 0;
    if (master_enable) fov |= kReqFlagMaster;
    if (allow_alpha_head) fov |= kReqFlagAlphaHead;
    if (pin_exact_policy) fov |= kReqFlagPinExact;

    blk->req_queue[idx].req_seq        = next_seq;
    blk->req_queue[idx].flags_override = fov;
    blk->req_queue[idx].hint_route     = hint_route;
    blk->req_queue[idx].policy         = pol;
    blk->req_queue_head               += 1u;
    blk->req_queue_mode                = 1u;
    blk->ctrl_seq                     += 1u;
    return next_seq;
}

}  /* namespace v4 */
}  /* namespace ocast */
