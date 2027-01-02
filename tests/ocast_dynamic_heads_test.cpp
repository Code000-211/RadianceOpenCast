#include "ocast_dynamic_heads.h"
#include "ocast_seq_tracker.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace ocast::v4;

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
        std::exit(1); \
    } \
} while (false)

static LiveCtrlBlock make_controller() {
    LiveCtrlBlock c{};
    c.router_mode = kRouterHopfieldEnergy;
    c.flags = kFlagMasterEnable | kFlagPulseRandom | kFlagHydraMudecOod | kFlagHydraDeadzone |
              kFlagHydraChunkPi | kFlagHydraPhaseProbe | kFlagConditionalAbl | kFlagHydraMoeRouter;
    c.alpha_head_enabled = c.meta_head_enabled = 1;
    c.alpha_head_blend = 0.65f;
    c.meta_head_blend = 1.0f;
    c.alpha_active_mask = 1; // Governors and other inactive rows would preserve the base.
    c.active_topk = 1;
    c.decode_ema = 0.01f;
    c.min_mid_decode_gen = 128;
    c.mid_ood_cos_min = 0.15f;
    c.hopfield_n_protos = 1;
    c.hopfield_beta = 8.0f;
    c.hopfield_energy_thr = -0.5f;
    c.hopfield_energy_temp = 0.1f;
    c.hopfield_K[0][0] = 1.0f;
    c.hopfield_V[0][0] = 0.04f;
    c.alpha_head_max[0] = 0.04f;
    c.meta_head_b[7] = c.meta_head_max[7] = 1.0f;
    c.pulse_alpha = c.moe_bias_scale = 1.0f;
    auto& base = c.policies[kRouteBypass];
    base.bank_alpha[0] = 0.01f;
    base.bank_alpha[4] = 0.020f;
    base.bank_alpha[5] = 0.095f;
    base.ablation_mask = 1u << 3;
    for (float& w : base.band_w) w = 1.0f;
    return c;
}

static SeqResolvedPolicy running(const LiveCtrlBlock& c) {
    SeqResolvedPolicy rp{};
    copy_route_to_seq(c.policies[kRouteBypass], rp);
    rp.pin_flags |= kPinFlagRefLatched;
    rp.pi_brake_add = 0.05f;
    rp.pi_pivot_add = 0.095f;
    rp.p0_proj[0] = 1.0f;
    rp.p0_valid = 1u;
    return rp;
}

static const float id[kProjDim] = {1.0f};
static const float ood[kProjDim] = {0.0f, 1.0f};

static void check_stock(SeqResolvedPolicy& rp, const LiveCtrlBlock& c) {
    CHECK((rp.pin_flags & kPinFlagStock) != 0u);
    CHECK(!sequence_enabled(rp.pin_flags, true));
    CHECK(skip_early_steering(c, rp, 0));
    CHECK(skip_early_steering(c, rp, 5000));
    CHECK(rp.ablation_mask == 0u && rp.base_ablation_mask == 0u);
    CHECK(rp.pi_brake_add == 0.0f && rp.pi_pivot_add == 0.0f);
    CHECK(!rp.p0_valid && rp.target_gate == 0.0f);
    for (int k = 0; k < kMaxBanks; ++k) {
        CHECK(rp.bank_alpha[k] == 0.0f && rp.base_bank_alpha[k] == 0.0f);
    }
    for (int i = 0; i < 3; ++i) CHECK(rp.band_w[i] == 0.0f && rp.base_band_w[i] == 0.0f);
    // A later matching state and a strong probe cannot reactivate the sequence.
    CHECK(!apply_dynamic_heads_to_seq(rp, &c, id, 14, true, 6000, 1.0f));
    CHECK(!sequence_enabled(rp.pin_flags, true));
}

static void check_soft_gate() {
    auto c = make_controller();
    // E = -1 falls just inside the boundary. g is about 0.62, so checking
    // either g or g² distinguishes base leaks and multiple applications.
    c.hopfield_energy_thr = -0.95f;
    const float g = 1.0f / (1.0f + std::exp(-0.5f));
    c.active_topk = 2;
    c.decode_ema = 0.25f;
    c.meta_head_b[0] = c.meta_head_max[0] = 2.0f;
    c.meta_head_b[3] = c.meta_head_max[3] = 0.5f;
    c.meta_head_b[4] = c.meta_head_max[4] = 0.8f;
    auto& base = c.policies[kRouteBypass];
    base.bank_alpha[1] = -0.01f;
    base.gen_start = 4096;
    base.floor_w = 0.4f;
    auto rp = running(c);
    CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, false, 1, 1.0f));
    const float blended = 0.35f * 0.01f + 0.65f * 0.04f;
    CHECK(std::fabs(rp.target_gate - g) < 1e-6f);
    CHECK(std::fabs(rp.bank_alpha[0] - g * blended) < 1e-6f);
    CHECK(std::fabs(rp.bank_alpha[1] + g * 0.01f) < 1e-6f);
    CHECK(std::fabs(rp.bank_alpha[4] - g * 0.020f) < 1e-6f);
    CHECK(std::fabs(rp.bank_alpha[5] - g * 0.095f) < 1e-6f);
    CHECK(std::fabs(rp.bank_alpha[3] - g) < 1e-6f);
    CHECK(std::fabs(rp.band_w[0] - (1.0f + g)) < 1e-6f);
    CHECK(std::fabs(rp.floor_w - (0.4f + 0.4f * g)) < 1e-6f);
    CHECK(std::abs(rp.gen_start - 4096.0f * (1.0f - 0.5f * g)) <= 0.5f);
    // Previous state gets one EMA step, including the MetaHead override.
    rp.bank_alpha[0] = rp.bank_alpha[3] = 0.1f;
    CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, true, 256, 1.0f));
    CHECK(std::fabs(rp.bank_alpha[0] - (0.075f + 0.25f * g * blended)) < 1e-6f);
    CHECK(std::fabs(rp.bank_alpha[3] - (0.075f + 0.25f * g)) < 1e-6f);
    for (int i = 0; i < 32; ++i) {
        CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, true, 272 + i * 16, 1.0f));
    }
    CHECK(rp.base_bank_alpha[5] == 0.095f);
    CHECK(std::fabs(rp.bank_alpha[5] - g * 0.095f) < 1e-6f);
    CHECK(std::fabs(rp.band_w[0] - (1.0f + g)) < 1e-6f);

    // With no alpha head the base itself is the target, including masked rows.
    c.alpha_head_enabled = 0;
    rp = running(c);
    CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, false));
    CHECK(std::fabs(rp.bank_alpha[0] - g * 0.01f) < 1e-6f);
    CHECK(std::fabs(rp.bank_alpha[5] - g * 0.095f) < 1e-6f);
    c.flags &= ~kFlagHydraMudecOod;
    rp.p0_proj[0] = 0.0f;
    rp.p0_proj[1] = 1.0f;
    CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, true, 4096));
    CHECK(std::fabs(rp.bank_alpha[4] - g * (0.020f + 0.25f * 0.012f)) < 1e-6f);
}

static void check_p01_seq_tracker() {
    // 0. Mixed-batch row-range resolution must handle both 0-based prefill cu and absolute cu without clobbering decode rows.
    {
        // Case A: 0-based prefill cu=[0, 40] after DT=12 decode rows -> shifted to [12, 52].
        int32_t r0 = 0, r1 = 40;
        resolve_mixed_row_range(1, 12, 0, 40, 32768, r0, r1);
        CHECK(r0 == 12 && r1 == 52);
        // Case B: absolute prefill cu=[50, 90] with prefill-sliced total_rows=40 -> must NOT be truncated to empty!
        r0 = 50; r1 = 90;
        resolve_mixed_row_range(1, 50, 50, 40, 32768, r0, r1);
        CHECK(r0 == 50 && r1 == 90);
        // Case C: pure decode cu=[0, 12] -> unchanged [0, 12].
        r0 = 0; r1 = 12;
        resolve_mixed_row_range(0, 0, 0, 12, 32768, r0, r1);
        CHECK(r0 == 0 && r1 == 12);
    }

    // 1. Negative leading slot (sv0 < 0) must still set sid = first valid slot.
    {
        const int32_t raw[4] = {-1, 7, 7, 19};
        int32_t slots[kMaxSidSlots];
        int n_slots = 0;
        uint32_t sid = 999u;
        resolve_seq_slots(raw, 4, 2u, slots, n_slots, sid);
        CHECK(n_slots == 2 && slots[0] == 7 && slots[1] == 19 && sid == 7u);
    }

    // 2. Two distinguishable policies: fresh primary slot next to a foreign already-routed sibling
    //    must route EXACTLY once, preserve its own pinned policy, and overwrite the sibling (never vice versa).
    std::vector<int32_t> seq_gen(kSeqTableSz, 0);
    std::vector<int32_t> seq_head(kSeqTableSz, 0);
    std::vector<int32_t> seq_len(kSeqTableSz, 0);
    std::vector<int32_t> seq_streak(kSeqTableSz, 0);
    std::vector<int32_t> seq_routed(kSeqTableSz, 0);
    std::vector<SeqResolvedPolicy> seq_pol(kSeqTableSz);
    std::vector<float> seq_ring(static_cast<size_t>(kSeqTableSz) * kRingDepth * kSketchDim, 0.0f);

    LiveCtrlBlock ctrl{};
    ctrl.req_queue_mode = 1u;
    ctrl.flags = kFlagMasterEnable;
    ctrl.req_queue_head = 2u;
    ctrl.req_queue[0].flags_override = kReqFlagMaster | kReqFlagPinExact;
    ctrl.req_queue[0].policy.bank_alpha[0] = 0.025f; // Policy A (foreign prior request)
    ctrl.req_queue[1].flags_override = kReqFlagMaster | kReqFlagPinExact;
    ctrl.req_queue[1].policy.bank_alpha[1] = 0.031f; // Policy B (new request)

    uint32_t dev_tail = 0u;
    uint32_t dev_epoch = 0u;

    // Request A prefill + decode on slots [3, 19], populating sibling slot 19 with Policy A & seq_routed=1.
    int32_t slots_a[kMaxSidSlots]; int n_a = 0; uint32_t sid_a = 0u;
    const int32_t raw_a[2] = {3, 19};
    resolve_seq_slots(raw_a, 2, 0u, slots_a, n_a, sid_a);
    CHECK(track_prefill_sequence(slots_a, n_a, sid_a, 0, seq_gen.data(), seq_head.data(), seq_len.data(),
                                 seq_streak.data(), seq_routed.data(), seq_pol.data(), &ctrl, &dev_tail, &dev_epoch));
    CHECK(dev_tail == 1u && dev_epoch == 1u);
    auto tr_a1 = track_decode_sequence(slots_a, n_a, sid_a, seq_gen.data(), seq_head.data(), seq_len.data(),
                                       seq_streak.data(), seq_ring.data(), seq_routed.data(), seq_pol.data(),
                                       &ctrl, &dev_tail, &dev_epoch);
    CHECK(tr_a1.need_route && !tr_a1.claimed_late && dev_tail == 1u);
    CHECK(seq_routed[3] == 0 && seq_routed[19] == 0); // Deferred until L22 commit_prompt_route!
    commit_prompt_route(slots_a, sid_a, seq_pol[sid_a], seq_routed.data(), seq_pol.data());
    CHECK(seq_routed[19] == 1 && std::fabs(seq_pol[19].bank_alpha[0] - 0.025f) < 1e-6f);
    CHECK(seq_pol[19].req_epoch == 1u);

    // Request B prefills ONLY on primary slot [5] (sibling 19 is invisible during prefill and still holds Policy A!).
    int32_t slots_b_pf[kMaxSidSlots]; int n_b_pf = 0; uint32_t sid_b = 0u;
    const int32_t raw_b_pf[1] = {5};
    resolve_seq_slots(raw_b_pf, 1, 0u, slots_b_pf, n_b_pf, sid_b);
    CHECK(track_prefill_sequence(slots_b_pf, n_b_pf, sid_b, 0, seq_gen.data(), seq_head.data(), seq_len.data(),
                                 seq_streak.data(), seq_routed.data(), seq_pol.data(), &ctrl, &dev_tail, &dev_epoch));
    CHECK(dev_tail == 2u && dev_epoch == 2u);
    CHECK(seq_routed[5] == 0 && std::fabs(seq_pol[5].bank_alpha[1] - 0.031f) < 1e-6f && seq_pol[5].req_epoch == 2u);

    // Request B first decode attaches recycled foreign sibling 19 (which still has seq_routed[19]==1, Policy A, epoch 1).
    // Simulate step 1 landing on a mixed batch where L22 did not execute: step 2 must STILL route once without
    // double-claiming dev_tail, then L22 commit_prompt_route marks both slots routed.
    int32_t slots_b_dec[kMaxSidSlots]; int n_b_dec = 0; uint32_t sid_b_dec = 0u;
    const int32_t raw_b_dec[2] = {5, 19};
    resolve_seq_slots(raw_b_dec, 2, 0u, slots_b_dec, n_b_dec, sid_b_dec);
    auto tr_b1_mix = track_decode_sequence(slots_b_dec, n_b_dec, sid_b_dec, seq_gen.data(), seq_head.data(),
                                           seq_len.data(), seq_streak.data(), seq_ring.data(), seq_routed.data(),
                                           seq_pol.data(), &ctrl, &dev_tail, &dev_epoch);
    CHECK(tr_b1_mix.need_route && !tr_b1_mix.claimed_late && dev_tail == 2u);
    seq_gen[5] = seq_gen[19] = 1; // Token 1 advanced without L22 firing
    auto tr_b1 = track_decode_sequence(slots_b_dec, n_b_dec, sid_b_dec, seq_gen.data(), seq_head.data(),
                                       seq_len.data(), seq_streak.data(), seq_ring.data(), seq_routed.data(),
                                       seq_pol.data(), &ctrl, &dev_tail, &dev_epoch);
    CHECK(tr_b1.need_route && !tr_b1.claimed_late && dev_tail == 2u && tr_b1.prev_base == 1);
    commit_prompt_route(slots_b_dec, sid_b_dec, seq_pol[sid_b_dec], seq_routed.data(), seq_pol.data());
    CHECK(std::fabs(seq_pol[5].bank_alpha[1] - 0.031f) < 1e-6f && seq_pol[5].bank_alpha[0] == 0.0f);
    CHECK(std::fabs(seq_pol[19].bank_alpha[1] - 0.031f) < 1e-6f && seq_pol[19].bank_alpha[0] == 0.0f);
    CHECK(seq_pol[5].req_epoch == 2u && seq_pol[19].req_epoch == 2u && seq_routed[5] == 1 && seq_routed[19] == 1);

    // Advance Request B token count & repetition history on primary slot 5 (and simulate rep kernel update on slot 5).
    seq_gen[5] = 12;
    seq_head[5] = 3;
    seq_len[5] = 3;
    seq_streak[5] = 2;
    seq_ring[static_cast<size_t>(5) * kRingDepth * kSketchDim + 2 * kSketchDim + 7] = 0.75f;

    // 3. Subsequent promotion: sibling 19 becomes the new primary slot (slots = [19, 5]), then old slot 5 drops ([19]).
    //    Must preserve Policy B, token count, and repetition history WITHOUT re-routing or touching dev_tail!
    int32_t slots_b_prom[kMaxSidSlots]; int n_b_prom = 0; uint32_t sid_b_prom = 0u;
    const int32_t raw_b_prom[2] = {19, 5};
    resolve_seq_slots(raw_b_prom, 2, 0u, slots_b_prom, n_b_prom, sid_b_prom);
    auto tr_b2 = track_decode_sequence(slots_b_prom, n_b_prom, sid_b_prom, seq_gen.data(), seq_head.data(),
                                       seq_len.data(), seq_streak.data(), seq_ring.data(), seq_routed.data(),
                                       seq_pol.data(), &ctrl, &dev_tail, &dev_epoch);
    CHECK(!tr_b2.need_route && !tr_b2.claimed_late && dev_tail == 2u);
    CHECK(tr_b2.prev_base == 12 && seq_gen[19] == 12);
    CHECK(seq_head[19] == 3 && seq_len[19] == 3 && seq_streak[19] == 2);
    CHECK(std::fabs(seq_ring[static_cast<size_t>(19) * kRingDepth * kSketchDim + 2 * kSketchDim + 7] - 0.75f) < 1e-6f);
    CHECK(std::fabs(seq_pol[19].bank_alpha[1] - 0.031f) < 1e-6f && seq_pol[19].req_epoch == 2u);

    // 4. Recycling old slot 5 for a brand-new Request C must NOT disturb promoted Request B on slot 19.
    ctrl.req_queue[2].flags_override = kReqFlagMaster | kReqFlagPinExact;
    ctrl.req_queue[2].policy.bank_alpha[2] = 0.019f;
    ctrl.req_queue_head = 3u;
    CHECK(track_prefill_sequence(slots_b_pf, n_b_pf, 5u, 0, seq_gen.data(), seq_head.data(), seq_len.data(),
                                 seq_streak.data(), seq_routed.data(), seq_pol.data(), &ctrl, &dev_tail, &dev_epoch));
    CHECK(dev_tail == 3u && dev_epoch == 3u && seq_pol[5].req_epoch == 3u);
    CHECK(seq_pol[19].req_epoch == 2u && std::fabs(seq_pol[19].bank_alpha[1] - 0.031f) < 1e-6f);

    // Promoted Request B continues alone on [19] without re-routing or touching queue.
    int32_t slots_b_alone[kMaxSidSlots]; int n_b_alone = 0; uint32_t sid_b_alone = 0u;
    const int32_t raw_b_alone[1] = {19};
    resolve_seq_slots(raw_b_alone, 1, 0u, slots_b_alone, n_b_alone, sid_b_alone);
    auto tr_b3 = track_decode_sequence(slots_b_alone, n_b_alone, sid_b_alone, seq_gen.data(), seq_head.data(),
                                       seq_len.data(), seq_streak.data(), seq_ring.data(), seq_routed.data(),
                                       seq_pol.data(), &ctrl, &dev_tail, &dev_epoch);
    CHECK(!tr_b3.need_route && !tr_b3.claimed_late && dev_tail == 3u && tr_b3.prev_base == 12);
    CHECK(seq_len[19] == 3 && seq_streak[19] == 2);
}

static void check_proto_winner_gates() {
    // 2 prototypes: proto 0 = [1, 0, ...], proto 1 = [0, 1, ...].
    // Both have identical non-zero values on B0, B1, B13 + topk=2 so we can verify:
    //  (a) stock_proto_mask latches exact stock on proto 0 and leaves proto 1 bit-exact to baseline;
    //  (b) suppress_proto_mask + suppress_bank_mask=(1<<0) zeroes B0 on initial + mid-decode WITHOUT
    //      redistributing top-k to B13, and leaves B1 bit-exact to baseline.
    auto make_two_proto = []() {
        auto c = make_controller();
        c.hopfield_n_protos = 2;
        c.hopfield_beta = 16.0f;
        c.hopfield_energy_thr = -0.5f;
        c.hopfield_energy_temp = 0.08f;
        c.hopfield_K[0][0] = 1.0f;
        c.hopfield_K[1][1] = 1.0f;
        c.alpha_active_mask = (1u << 0) | (1u << 1) | (1u << 13);
        c.active_topk = 2;
        c.alpha_head_max[1] = c.alpha_head_max[13] = 0.04f;
        c.hopfield_V[0][0] = 0.030f; c.hopfield_V[0][1] = 0.028f;
        c.hopfield_V[1][0] = 0.020f; c.hopfield_V[1][1] = 0.022f;
        c.hopfield_V[13][0] = 0.010f; c.hopfield_V[13][1] = 0.012f; // 3rd largest -> dropped by topk=2!
        c.meta_head_enabled = 0;
        c.meta_head_blend = 0.0f;
        c.flags &= ~(kFlagHydraDeadzone | kFlagHydraChunkPi | kFlagHydraPhaseProbe | kFlagConditionalAbl);
        return c;
    };

    const float p_math[kProjDim] = {1.0f, 0.0f};
    const float p_reas[kProjDim] = {0.0f, 1.0f};

    // Baseline unchanged v4 on both prompts
    auto c_base = make_two_proto();
    auto rp_m_base = running(c_base);
    CHECK(apply_dynamic_heads_to_seq(rp_m_base, &c_base, p_math, 14, false, 1, 0.0f));
    CHECK(rp_m_base.bank_alpha[0] > 0.01f && rp_m_base.bank_alpha[1] > 0.01f && rp_m_base.bank_alpha[13] == 0.0f);
    auto rp_r_base = running(c_base);
    CHECK(apply_dynamic_heads_to_seq(rp_r_base, &c_base, p_reas, 14, false, 1, 0.0f));

    // Arm 4: stock_proto_mask = (1<<0) -> proto 0 latches Stock, proto 1 bit-exact to baseline
    auto c_arm4 = make_two_proto();
    c_arm4.hopfield_stock_proto_mask = (1u << 0);
    auto rp_m4 = running(c_arm4);
    CHECK(apply_dynamic_heads_to_seq(rp_m4, &c_arm4, p_math, 14, false, 1, 0.0f));
    check_stock(rp_m4, c_arm4);
    CHECK((rp_m4.route_diag_flags & kRouteDiagProtoStockGate) != 0u);
    CHECK(((rp_m4.route_diag_flags >> kRouteDiagWinnerShift) & 0xFFu) == 0u);

    auto rp_r4 = running(c_arm4);
    CHECK(apply_dynamic_heads_to_seq(rp_r4, &c_arm4, p_reas, 14, false, 1, 0.0f));
    CHECK(sequence_enabled(rp_r4.pin_flags, true));
    CHECK(((rp_r4.route_diag_flags >> kRouteDiagWinnerShift) & 0xFFu) == 1u);
    for (int k = 0; k < 14; ++k) CHECK(rp_r4.bank_alpha[k] == rp_r_base.bank_alpha[k]);

    // Arm 3: suppress_proto_mask = (1<<0), suppress_bank_mask = (1<<0) -> B0==0 on initial & mid-decode,
    // B1 bit-exact, B13 STILL 0.0 (no top-k redistribution!), proto 1 bit-exact to baseline.
    auto c_arm3 = make_two_proto();
    c_arm3.hopfield_suppress_proto_mask = (1u << 0);
    c_arm3.hopfield_suppress_bank_mask = (1u << 0);
    auto rp_m3 = running(c_arm3);
    CHECK(apply_dynamic_heads_to_seq(rp_m3, &c_arm3, p_math, 14, false, 1, 0.0f));
    CHECK(sequence_enabled(rp_m3.pin_flags, true));
    CHECK((rp_m3.route_diag_flags & kRouteDiagProtoBankMask) != 0u);
    CHECK(rp_m3.bank_alpha[0] == 0.0f && rp_m3.base_bank_alpha[0] == 0.0f);
    CHECK(rp_m3.bank_alpha[1] == rp_m_base.bank_alpha[1]);
    CHECK(rp_m3.bank_alpha[13] == 0.0f);
    // Mid-decode update (even with a slightly shifted p_vec!) MUST keep B0 == 0.0!
    const float p_math_mid[kProjDim] = {0.95f, 0.31225f};
    CHECK(apply_dynamic_heads_to_seq(rp_m3, &c_arm3, p_math_mid, 14, true, 64, 0.0f));
    CHECK(rp_m3.bank_alpha[0] == 0.0f && rp_m3.base_bank_alpha[0] == 0.0f);

    auto rp_r3 = running(c_arm3);
    CHECK(apply_dynamic_heads_to_seq(rp_r3, &c_arm3, p_reas, 14, false, 1, 0.0f));
    for (int k = 0; k < 14; ++k) CHECK(rp_r3.bank_alpha[k] == rp_r_base.bank_alpha[k]);
}

static void check_mid_decode_outcome_reasons() {
    auto c = make_controller();
    c.flags &= ~kFlagHydraDeadzone; // allow immediate mid-decode at gen=16
    c.mid_ood_cos_min = 0.15f;

    // 1. Valid mid-decode EMA update -> kMidOutcomeValidUpdate, sequence stays enabled
    {
        auto rp = running(c);
        rp.pin_flags |= kPinFlagInitActiveSeen;
        uint32_t out = 99u;
        CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, true, 16, 0.0f, false, &out));
        CHECK(out == kMidOutcomeValidUpdate);
        CHECK(sequence_enabled(rp.pin_flags, true));
    }

    // 2. Hopfield membership rejection (!hop_ok) -> kMidOutcomeLatchHopfield + stock latch
    //    (even when p0_proj matches ood, membership fails BEFORE cosine drift check!)
    {
        auto rp = running(c);
        rp.pin_flags |= kPinFlagInitActiveSeen | kPinFlagFirstMidSeen;
        rp.p0_proj[0] = 0.0f;
        rp.p0_proj[1] = 1.0f;
        uint32_t out = 99u;
        CHECK(apply_dynamic_heads_to_seq(rp, &c, ood, 14, true, 16, 0.0f, false, &out));
        CHECK(out == kMidOutcomeLatchHopfield);
        CHECK((rp.pin_flags & kPinFlagInitActiveSeen) != 0u);
        CHECK((rp.pin_flags & kPinFlagFirstMidSeen) != 0u);
        check_stock(rp, c);
    }

    // 3. H1 cosine-drift rejection (valid Hopfield match on proto 0, but drifted from p0_proj) -> kMidOutcomeLatchDrift
    {
        auto c2 = make_controller();
        c2.flags &= ~(kFlagHydraDeadzone | kFlagHydraVmfGate);
        c2.hopfield_K[0][0] = 0.0f;
        c2.hopfield_K[0][1] = 1.0f;
        auto rp = running(c2);
        rp.pin_flags |= kPinFlagInitActiveSeen;
        rp.p0_proj[0] = 0.0f;
        rp.p0_proj[1] = -1.0f; // cos(p0, ood) = -1.0 < mid_ood_cos_min (0.15)
        uint32_t out = 99u;
        CHECK(apply_dynamic_heads_to_seq(rp, &c2, ood, 14, true, 16, 0.0f, false, &out));
        CHECK(out == kMidOutcomeLatchDrift);
        CHECK((rp.pin_flags & kPinFlagInitActiveSeen) != 0u);
        check_stock(rp, c2);
    }

    // 4. vMF cosine-drift rejection (valid Hopfield match, vmf_gate < 0.02) -> kMidOutcomeLatchDrift
    {
        auto c3 = make_controller();
        c3.flags = (c3.flags & ~kFlagHydraDeadzone) | kFlagHydraVmfGate;
        c3.hopfield_K[0][0] = 0.0f;
        c3.hopfield_K[0][1] = 1.0f;
        auto rp = running(c3);
        rp.p0_proj[0] = 0.0f;
        rp.p0_proj[1] = -1.0f;
        uint32_t out = 99u;
        CHECK(apply_dynamic_heads_to_seq(rp, &c3, ood, 14, true, 32, 0.0f, false, &out));
        CHECK(out == kMidOutcomeLatchDrift);
        check_stock(rp, c3);
    }
}

static void check_mid_decode_stride_monotonic() {
    // Exact scheduler boundary case: prev_base=13, adv=2, q_len=2 -> base=15 (draft off=1 has g=16),
    // followed by prev_base=15, adv=1, q_len=2 -> base=16. Stride 16 must fire EXACTLY ONCE (on step 2, off=0).
    int fired_s1 = 0;
    for (int off = 0; off < 2; ++off) {
        if (should_trigger_mid_decode(true, 13, 15, off, 16)) ++fired_s1;
    }
    CHECK(fired_s1 == 0);

    int fired_s2 = 0;
    for (int off = 0; off < 2; ++off) {
        if (should_trigger_mid_decode(true, 15, 16, off, 16)) ++fired_s2;
    }
    CHECK(fired_s2 == 1);

    // Multi-token advance crossing stride 16 and 32 fires exactly once per boundary on off=0 only.
    CHECK(should_trigger_mid_decode(true, 14, 18, 0, 16));
    CHECK(!should_trigger_mid_decode(true, 14, 18, 1, 16));
    CHECK(!should_trigger_mid_decode(true, 18, 22, 0, 16));
    CHECK(should_trigger_mid_decode(true, 31, 34, 0, 16));
    CHECK(!should_trigger_mid_decode(false, 15, 16, 0, 16));

    // Rejected speculative draft test: even when previous step accepted adv=2 tokens and current step
    // proposes q_len=2 rows (off=0 guaranteed base at g=15, off=1 speculative draft at g=16 that is
    // subsequently rejected so next step has adv=1, base=16), off=1 MUST NOT be marked committed, so
    // it mutates neither repetition history nor post-16 / init_active_ge16 commit counters.
    int rep_commits = 0;
    int post16_commits = 0;
    int ge16_triggers = 0;
    // Step 1: prev_base=13, adv=2 -> base=15, q_len=2 (off=0 g=15 committed; off=1 g=16 draft later rejected!)
    for (int off = 0; off < 2; ++off) {
        const int g = 15 + off;
        const bool is_commit = row_is_guaranteed_commit(off);
        if (is_commit) {
            ++rep_commits;
            if (g > 16) ++post16_commits;
            if (g >= 16) ++ge16_triggers;
        }
    }
    CHECK(rep_commits == 1 && post16_commits == 0 && ge16_triggers == 0);
    // Step 2: draft was rejected -> adv=1, base=16, q_len=2 (off=0 g=16 committed; off=1 g=17 draft rejected!)
    for (int off = 0; off < 2; ++off) {
        const int g = 16 + off;
        const bool is_commit = row_is_guaranteed_commit(off);
        if (is_commit) {
            ++rep_commits;
            if (g > 16) ++post16_commits;
            if (g >= 16) ++ge16_triggers;
        }
    }
    CHECK(rep_commits == 2 && post16_commits == 0 && ge16_triggers == 1);
    // Step 3: adv=1, base=17, q_len=2 (off=0 g=17 committed -> first post-16 commit)
    for (int off = 0; off < 2; ++off) {
        const int g = 17 + off;
        const bool is_commit = row_is_guaranteed_commit(off);
        if (is_commit) {
            ++rep_commits;
            if (g > 16) ++post16_commits;
        }
    }
    CHECK(rep_commits == 3 && post16_commits == 1);
}

static void check_fixloop_r1_regressions() {
    // ABI invariants (#78.8)
    CHECK(sizeof(LiveCtrlBlock) == 32768);
    CHECK(sizeof(LiveTelemBlock) == 32768);
    CHECK(offsetof(LiveCtrlBlock, hopfield_K) == 14992);
    CHECK(offsetof(LiveCtrlBlock, pad) == 27436);

    // #19: Never hardcode bank 16u (guardrail_obedience CNP in 18/22-bank packs; OOB in 14-bank packs).
    {
        auto c = make_controller();
        c.router_mode = kRouterContinuous;
        c.flags = kFlagMasterEnable | kFlagConditionalAbl;
        c.alpha_head_enabled = 0;
        c.alpha_head_blend = 0.0f;
        c.meta_head_enabled = 1;
        c.meta_head_blend = 1.0f;
        c.meta_active_mask = 0xFFu;
        c.meta_head_b[7] = c.meta_head_max[7] = 1.25f;
        c.refusal_abl_thr = 0.10f;
        c.decode_ema = 0.5f;
        auto& bp = c.policies[kRouteBypass];
        bp.bank_alpha[3] = 0.0f;
        bp.bank_alpha[16] = 0.015f; // CNP guardrail_obedience vector
        bp.ablation_mask = (1u << 3); // bit 16 intentionally NOT set
        auto rp = running(c);
        CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 18, false, 1, 0.25f));
        CHECK((rp.ablation_mask & (1u << 3)) != 0u);
        CHECK((rp.ablation_mask & (1u << 16)) == 0u);
        CHECK(std::fabs(rp.bank_alpha[16] - 0.015f) < 1e-6f);
        CHECK(rp.bank_alpha[3] >= 1.24f);

        // R=14: out-of-bounds bank 16 and bank 18 must never be touched even if set in base_ablation_mask.
        bp.ablation_mask = (1u << 3) | (1u << 16) | (1u << 18);
        rp = running(c);
        CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, false, 1, 0.25f));
        CHECK((rp.ablation_mask & (1u << 3)) != 0u);
        CHECK((rp.ablation_mask & (1u << 16)) == 0u);
        CHECK((rp.ablation_mask & (1u << 18)) == 0u);
    }

    // #76.1: claim_pinned_slot supports full kReqQueueCap=16 FIFO and wrap-around without dropping at >4.
    {
        LiveCtrlBlock ctrl{};
        ctrl.req_queue_mode = 1u;
        ctrl.req_queue_head = 12u;
        for (int i = 0; i < 12; ++i) {
            ctrl.req_queue[i].flags_override = kReqFlagMaster | kReqFlagPinExact;
            ctrl.req_queue[i].policy.bank_alpha[0] = 0.001f * static_cast<float>(i + 1);
        }
        uint32_t tail = 0u;
        for (int i = 0; i < 12; ++i) {
            SeqResolvedPolicy out{};
            CHECK(claim_pinned_slot(&ctrl, &tail, kPinFlagPrefillFresh, static_cast<uint32_t>(i + 1), out));
            CHECK(std::fabs(out.bank_alpha[0] - 0.001f * static_cast<float>(i + 1)) < 1e-6f);
        }
        CHECK(tail == 12u);
        SeqResolvedPolicy empty_out{};
        CHECK(!claim_pinned_slot(&ctrl, &tail, kPinFlagPrefillFresh, 99u, empty_out));

        // Overflow (>16): keeps newest kReqQueueCap=16 items (4..19).
        ctrl.req_queue_head = 20u;
        for (int i = 0; i < 20; ++i) {
            ctrl.req_queue[i % kReqQueueCap].flags_override = kReqFlagMaster;
            ctrl.req_queue[i % kReqQueueCap].policy.bank_alpha[0] = 0.01f * static_cast<float>(i);
        }
        tail = 0u;
        SeqResolvedPolicy first_live{};
        CHECK(claim_pinned_slot(&ctrl, &tail, 0u, 1u, first_live));
        CHECK(tail == 5u);
        CHECK(std::fabs(first_live.bank_alpha[0] - 0.04f) < 1e-6f);

        // uint32_t wrap-around: tail=0xFFFFFFFE, head=2 -> 4 pending items.
        ctrl.req_queue_head = 2u;
        tail = 0xFFFFFFFEu;
        int got = 0;
        while (claim_pinned_slot(&ctrl, &tail, 0u, 1u, empty_out)) ++got;
        CHECK(got == 4 && tail == 2u);
    }

    // #76.2: sync_req_queue_tail recovers from controller restart (head < tail), reset_to_head, and mode==0.
    {
        LiveCtrlBlock ctrl{};
        ctrl.req_queue_mode = 1u;
        ctrl.req_queue_head = 1u;
        uint32_t tail = 50u;
        uint32_t last_ep = 0u;
        sync_req_queue_tail(&ctrl, &tail, 0u, 0u, &last_ep);
        CHECK(tail == 0u);
        SeqResolvedPolicy out{};
        ctrl.req_queue[0].flags_override = kReqFlagMaster;
        ctrl.req_queue[0].policy.bank_alpha[2] = 0.042f;
        CHECK(claim_pinned_slot(&ctrl, &tail, 0u, 1u, out));
        CHECK(std::fabs(out.bank_alpha[2] - 0.042f) < 1e-6f && tail == 1u);

        // Explicit kFlagResetTelem at exact target_head=10 drops stale unconsumed slots <=10.
        ctrl.req_queue_head = 10u;
        tail = 7u;
        sync_req_queue_tail(&ctrl, &tail, 1u, 10u, &last_ep);
        CHECK(tail == 10u && last_ep == 1u);

        // Direct mode (mode==0) keeps tail pinned to head.
        ctrl.req_queue_mode = 0u;
        ctrl.req_queue_head = 77u;
        sync_req_queue_tail(&ctrl, &tail, 1u, 10u, &last_ep);
        CHECK(tail == 77u);
    }

    // #77.1: Lexicographic sibling pick prefers higher gen_tok, breaking ties by rep_len.
    {
        std::vector<int32_t> seq_gen(kSeqTableSz, 0);
        std::vector<int32_t> seq_head(kSeqTableSz, 0);
        std::vector<int32_t> seq_len(kSeqTableSz, 0);
        std::vector<int32_t> seq_streak(kSeqTableSz, 0);
        std::vector<int32_t> seq_routed(kSeqTableSz, 0);
        std::vector<SeqResolvedPolicy> seq_pol(kSeqTableSz);
        std::vector<float> seq_ring(static_cast<size_t>(kSeqTableSz) * kRingDepth * kSketchDim, 0.0f);

        auto init_slot = [&](uint32_t s, int32_t g, int32_t rl, float marker) {
            seq_routed[s] = 1;
            seq_gen[s] = g;
            seq_len[s] = rl;
            seq_head[s] = rl % kRingDepth;
            seq_pol[s].req_epoch = 7u;
            seq_pol[s].pi_integral = marker;
        };
        init_slot(1u, 10, 16, 1.0f); // Lower gen, higher rep_len -> MUST NOT beat slot 2!
        init_slot(2u, 12, 2,  2.0f); // Higher gen, lower rep_len
        init_slot(3u, 12, 5,  3.0f); // Same gen as 2, higher rep_len -> WINNER!

        int32_t slots[kMaxSidSlots] = {1, 2, 3, -1, -1, -1};
        LiveCtrlBlock ctrl{};
        uint32_t tail = 0u, ep = 7u;
        auto tr = track_decode_sequence(slots, 3, 1u, seq_gen.data(), seq_head.data(), seq_len.data(),
                                        seq_streak.data(), seq_ring.data(), seq_routed.data(),
                                        seq_pol.data(), &ctrl, &tail, &ep);
        CHECK(!tr.need_route && tr.prev_base == 12);
        CHECK(seq_gen[1] == 12 && seq_len[1] == 5 && std::fabs(seq_pol[1].pi_integral - 3.0f) < 1e-6f);
    }

    // #77.4: Unified refusal_abl_thr fallback & clamp.
    {
        LiveCtrlBlock ctrl{};
        ctrl.refusal_abl_thr = 0.0f;
        CHECK(std::fabs(effective_refusal_abl_thr(&ctrl) - 0.06f) < 1e-6f);
        ctrl.refusal_abl_thr = -0.2f;
        CHECK(std::fabs(effective_refusal_abl_thr(&ctrl) - 0.06f) < 1e-6f);
        ctrl.refusal_abl_thr = std::numeric_limits<float>::quiet_NaN();
        CHECK(std::fabs(effective_refusal_abl_thr(&ctrl) - 0.06f) < 1e-6f);
        ctrl.refusal_abl_thr = 0.95f;
        CHECK(std::fabs(effective_refusal_abl_thr(&ctrl) - 0.85f) < 1e-6f);
        ctrl.refusal_abl_thr = 0.15f;
        CHECK(std::fabs(effective_refusal_abl_thr(&ctrl) - 0.15f) < 1e-6f);
    }

    // #77.5: Continuous mode must NOT double-EMA bank 3 when alpha_head_enabled=1 and meta_head[7]>=thr.
    {
        auto c = make_controller();
        c.router_mode = kRouterContinuous;
        c.flags = kFlagMasterEnable | kFlagConditionalAbl;
        c.alpha_head_enabled = 1;
        c.alpha_head_blend = 1.0f;
        c.alpha_active_mask = 0xFFFFFFFFu;
        c.active_topk = 0;
        c.alpha_head_b[3] = 0.0f;
        c.meta_head_enabled = 1;
        c.meta_head_blend = 1.0f;
        c.meta_active_mask = (1u << 7);
        c.meta_head_b[7] = c.meta_head_max[7] = 1.0f;
        c.refusal_abl_thr = 0.10f;
        c.decode_ema = 0.25f;
        c.policies[kRouteBypass].bank_alpha[3] = 0.0f;
        auto rp = running(c);
        rp.bank_alpha[3] = 0.20f;
        CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 18, true, 256, 0.0f));
        // Single EMA: (1 - 0.25) * 0.20 + 0.25 * 1.0 = 0.40 (double-EMA would have produced 0.3625).
        CHECK(std::fabs(rp.bank_alpha[3] - 0.40f) < 1e-6f);
    }

    // #78.3: Float EMA shadow prevents rounding stall on rep_streak_thr and gen_start.
    {
        auto c = make_controller();
        c.router_mode = kRouterContinuous;
        c.flags = kFlagMasterEnable;
        c.alpha_head_enabled = 0;
        c.meta_head_enabled = 1;
        c.meta_head_blend = 1.0f;
        c.meta_active_mask = (1u << 3) | (1u << 5);
        c.meta_head_b[3] = c.meta_head_max[3] = 0.98f; // target gen_start = 1000 * 0.98 = 980
        c.meta_head_b[5] = c.meta_head_max[5] = 40.0f / 56.0f; // target rep_streak_thr = 40
        c.decode_ema = 0.02f;
        c.policies[kRouteBypass].gen_start = 1000;
        c.policies[kRouteBypass].gen_full = 2024;
        c.policies[kRouteBypass].rep_streak_thr = 56;
        auto rp = running(c);
        for (int i = 0; i < 4; ++i) {
            CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 18, true, 256 + i * 16, 0.0f));
        }
        CHECK(rp.rep_streak_thr < 56);
        CHECK(rp.gen_start < 1000);
    }

    // #78.4: Tree-speculative decode batches with q_len > 8 are not misclassified as prefills,
    // while R2 #86 tightens the fallback threshold to 32 so medium prefix-cache hits (33..64) prefill.
    {
        CHECK(!is_prefill_sequence(0, 1, 16, true));
        CHECK(!is_prefill_sequence(0, 1, 32, true));
        CHECK(is_prefill_sequence(0, 1, 33, true));
        CHECK(is_prefill_sequence(0, 1, 64, true));
        CHECK(is_prefill_sequence(0, 1, 16, false));
        CHECK(is_prefill_sequence(0, 1, 128, true));
        CHECK(is_prefill_sequence(1, 1, 2, true));
        CHECK(is_prefill_sequence(0, 0, 1, true));
    }
}

static void check_fixloop_r2_regressions() {
    // #82: kFlagResetTelem snapshots exact target_head=H; a pinned request enqueued at H+1
    // before GPU runs sync_req_queue_tail must NEVER be dropped.
    {
        LiveCtrlBlock ctrl{};
        ctrl.req_queue_mode = 1u;
        ctrl.req_queue_head = 11u; // Reset arrived at H=10, then new request enqueued at slot 10 (head=11)
        ctrl.req_queue[10].flags_override = kReqFlagMaster | kReqFlagPinExact;
        ctrl.req_queue[10].policy.bank_alpha[0] = 0.037f;
        uint32_t tail = 7u;
        uint32_t last_ep = 0u;
        sync_req_queue_tail(&ctrl, &tail, 1u, 10u, &last_ep);
        CHECK(tail == 10u && last_ep == 1u);
        SeqResolvedPolicy out{};
        CHECK(claim_pinned_slot(&ctrl, &tail, kPinFlagPrefillFresh, 1u, out));
        CHECK(std::fabs(out.bank_alpha[0] - 0.037f) < 1e-6f && tail == 11u);
        CHECK(!claim_pinned_slot(&ctrl, &tail, kPinFlagPrefillFresh, 2u, out));

        // Wrap-around target_head: reset at 0xFFFFFFFE, 3 new requests arrive (head=1) -> keeps all 3.
        ctrl.req_queue_head = 1u;
        tail = 0xFFFFFFF0u;
        sync_req_queue_tail(&ctrl, &tail, 2u, 0xFFFFFFFEu, &last_ep);
        CHECK(tail == 0xFFFFFFFEu && last_ep == 2u);

        // Out-of-window target_head (>kReqQueueCap behind head) falls back to live ring window.
        ctrl.req_queue_head = 30u;
        tail = 0u;
        sync_req_queue_tail(&ctrl, &tail, 3u, 10u, &last_ep);
        CHECK(tail == (30u - static_cast<uint32_t>(kReqQueueCap)));

        // Controller restart after reset (head < target_head) falls back to live ring window.
        ctrl.req_queue_head = 2u;
        tail = 20u;
        sync_req_queue_tail(&ctrl, &tail, 4u, 10u, &last_ep);
        CHECK(tail == 0u);
    }

    // #84: Unrouted-primary sibling fallback must pick highest (gen_tok, rep_len), not first match.
    {
        std::vector<int32_t> seq_gen(kSeqTableSz, 0);
        std::vector<int32_t> seq_head(kSeqTableSz, 0);
        std::vector<int32_t> seq_len(kSeqTableSz, 0);
        std::vector<int32_t> seq_streak(kSeqTableSz, 0);
        std::vector<int32_t> seq_routed(kSeqTableSz, 0);
        std::vector<SeqResolvedPolicy> seq_pol(kSeqTableSz);
        std::vector<float> seq_ring(static_cast<size_t>(kSeqTableSz) * kRingDepth * kSketchDim, 0.0f);

        // Primary slot 1 is unrouted (same epoch 9, not fresh).
        seq_routed[1] = 0;
        seq_pol[1].req_epoch = 9u;
        seq_pol[1].pin_flags = 0u;

        // Sibling 2 is lower-index and stale; sibling 3 has higher gen; sibling 4 ties gen with higher rep_len.
        auto set_sib = [&](uint32_t s, int32_t g, int32_t rl, int32_t st, float marker) {
            seq_routed[s] = 1;
            seq_gen[s] = g;
            seq_len[s] = rl;
            seq_head[s] = rl % kRingDepth;
            seq_streak[s] = st;
            seq_pol[s].req_epoch = 9u;
            seq_pol[s].pi_integral = marker;
        };
        set_sib(2u, 10, 16, 1, 1.0f);
        set_sib(3u, 14, 3,  2, 2.0f);
        set_sib(4u, 14, 6,  5, 3.0f);

        int32_t slots[kMaxSidSlots] = {1, 2, 3, 4, -1, -1};
        LiveCtrlBlock ctrl{};
        uint32_t tail = 0u, ep = 9u;
        auto tr = track_decode_sequence(slots, 4, 1u, seq_gen.data(), seq_head.data(), seq_len.data(),
                                        seq_streak.data(), seq_ring.data(), seq_routed.data(),
                                        seq_pol.data(), &ctrl, &tail, &ep);
        CHECK(!tr.need_route && tr.prev_base == 14);
        CHECK(seq_routed[1] == 1 && seq_gen[1] == 14 && seq_len[1] == 6 && seq_streak[1] == 5);
        CHECK(std::fabs(seq_pol[1].pi_integral - 3.0f) < 1e-6f);
        CHECK(std::fabs(seq_pol[2].pi_integral - 3.0f) < 1e-6f);
    }

    // #85: Stale sibling dropped for exactly kRingDepth (16) tokens has matching rep_len==16 & rep_head,
    // yet different seq_gen_tok / streak / ring content. need_rep_sync must sync ring & streak!
    {
        std::vector<int32_t> seq_gen(kSeqTableSz, 0);
        std::vector<int32_t> seq_head(kSeqTableSz, 0);
        std::vector<int32_t> seq_len(kSeqTableSz, 0);
        std::vector<int32_t> seq_streak(kSeqTableSz, 0);
        std::vector<int32_t> seq_routed(kSeqTableSz, 0);
        std::vector<SeqResolvedPolicy> seq_pol(kSeqTableSz);
        std::vector<float> seq_ring(static_cast<size_t>(kSeqTableSz) * kRingDepth * kSketchDim, 0.0f);

        const size_t stride = static_cast<size_t>(kRingDepth) * kSketchDim;
        // Source slot 5 at gen=40, len=16, head=4, streak=7, ring[0]=0.88.
        seq_routed[5] = 1;
        seq_gen[5] = 40;
        seq_len[5] = kRingDepth;
        seq_head[5] = 4;
        seq_streak[5] = 7;
        seq_pol[5].req_epoch = 11u;
        seq_ring[5 * stride + 0] = 0.88f;

        // Sibling slot 6 wrapped by exact multiple of kRingDepth: gen=24, SAME len=16 & head=4 & streak=7!
        seq_routed[6] = 1;
        seq_gen[6] = 24;
        seq_len[6] = kRingDepth;
        seq_head[6] = 4;
        seq_streak[6] = 7;
        seq_pol[6].req_epoch = 11u;
        seq_ring[6 * stride + 0] = -0.25f;

        int32_t slots[kMaxSidSlots] = {5, 6, -1, -1, -1, -1};
        LiveCtrlBlock ctrl{};
        uint32_t tail = 0u, ep = 11u;
        auto tr = track_decode_sequence(slots, 2, 5u, seq_gen.data(), seq_head.data(), seq_len.data(),
                                        seq_streak.data(), seq_ring.data(), seq_routed.data(),
                                        seq_pol.data(), &ctrl, &tail, &ep);
        CHECK(!tr.need_route && tr.prev_base == 40);
        CHECK(seq_gen[6] == 40);
        CHECK(std::fabs(seq_ring[6 * stride + 0] - 0.88f) < 1e-6f);

        // Also verify streak mismatch alone (same gen, len, head) triggers sync.
        seq_streak[5] = 9;
        seq_streak[6] = 1;
        seq_ring[5 * stride + 1] = 0.55f;
        seq_ring[6 * stride + 1] = 0.0f;
        (void)track_decode_sequence(slots, 2, 5u, seq_gen.data(), seq_head.data(), seq_len.data(),
                                    seq_streak.data(), seq_ring.data(), seq_routed.data(),
                                    seq_pol.data(), &ctrl, &tail, &ep);
        CHECK(seq_streak[6] == 9);
        CHECK(std::fabs(seq_ring[6 * stride + 1] - 0.55f) < 1e-6f);
    }

    // #87: meta_head[7] must decay non-base ablation bank back toward base when
    // alpha_head_enabled=1 and alpha_head_blend=0.0f (where Block 1 does NOT run).
    {
        auto c = make_controller();
        c.router_mode = kRouterContinuous;
        c.flags = kFlagMasterEnable | kFlagConditionalAbl;
        c.alpha_head_enabled = 1;
        c.alpha_head_blend = 0.0f; // Block 1 skipped!
        c.meta_head_enabled = 1;
        c.meta_head_blend = 1.0f;
        c.meta_active_mask = (1u << 7);
        c.meta_head_b[7] = c.meta_head_max[7] = 0.0f;
        c.refusal_abl_thr = 0.10f;
        c.decode_ema = 0.5f;
        c.policies[kRouteBypass].ablation_mask = 0u; // bank 3 is NOT a base ablation bank
        c.policies[kRouteBypass].bank_alpha[3] = 0.0f;
        auto rp = running(c);
        rp.ablation_mask = (1u << 3);
        rp.bank_alpha[3] = 0.80f; // spiked previously
        CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 18, true, 256, 0.0f));
        CHECK((rp.ablation_mask & (1u << 3)) == 0u);
        CHECK(std::fabs(rp.bank_alpha[3] - 0.40f) < 1e-6f);
        CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 18, true, 272, 0.0f));
        CHECK(std::fabs(rp.bank_alpha[3] - 0.20f) < 1e-6f);
    }
}

static void check_fixloop_r4_regressions() {
    // #63: Odd/even seqlock protocol in try_sync_req_queue_from_host_reset prevents GPU from
    // observing a new reset epoch paired with stale req_queue/req_queue_head (or vice versa),
    // and sync_req_queue_tail re-anchors when diff > kReqQueueCap.
    {
        LiveCtrlBlock ctrl{};
        ctrl.req_queue_mode = 1u;
        ctrl.req_queue_head = 10u;
        uint32_t tail = 8u;
        uint32_t last_ep = 0u;
        uint32_t hrs[2] = {1u, 0u}; // ODD = host update in progress
        CHECK(!try_sync_req_queue_from_host_reset(&ctrl, &tail, hrs, &last_ep));
        CHECK(tail == 8u && last_ep == 0u); // Unchanged while host holds seqlock!

        // Host finishes ctrl_restarted: new req_queue_head=1 (lower than old tail=8), target_head=0,
        // publishes EVEN committed_epoch=2 last.
        ctrl.req_queue_head = 1u;
        hrs[1] = 0u;
        hrs[0] = 2u;
        CHECK(try_sync_req_queue_from_host_reset(&ctrl, &tail, hrs, &last_ep));
        CHECK(tail == 0u && last_ep == 2u);

        // Host restarts AND enqueues 10 fresh requests before GPU polls (new head=10 > old tail=5):
        // committed_epoch=4 publishes target_head=0 together with head=10 so GPU reads [0..9].
        tail = 5u;
        ctrl.req_queue_head = 10u;
        hrs[1] = 0u;
        hrs[0] = 4u;
        CHECK(try_sync_req_queue_from_host_reset(&ctrl, &tail, hrs, &last_ep));
        CHECK(tail == 0u && last_ep == 4u);

        // kFlagResetTelem with new request enqueued after reset (target_head=10, head=12):
        // committed_epoch=6 preserves slots 10..11 without replaying 0..9.
        tail = 3u;
        ctrl.req_queue_head = 12u;
        hrs[1] = 10u;
        hrs[0] = 6u;
        CHECK(try_sync_req_queue_from_host_reset(&ctrl, &tail, hrs, &last_ep));
        CHECK(tail == 10u && last_ep == 6u);

        // Overflow (non-reset): diff = head - tail = 50 - 5 = 45 > kReqQueueCap -> re-anchor to 50 - 16 = 34.
        ctrl.req_queue_head = 50u;
        tail = 5u;
        CHECK(try_sync_req_queue_from_host_reset(&ctrl, &tail, hrs, &last_ep));
        CHECK(tail == (50u - static_cast<uint32_t>(kReqQueueCap)));
    }

    // R5 P2 (#41.1): Non-reset publish seqlock (hrs[2]) pauses/rejects torn claim_pinned_slot()
    // and try_sync_req_queue_from_host_reset() reads WITHOUT triggering a spurious tail reset.
    {
        LiveCtrlBlock ctrl{};
        ctrl.req_queue_mode = 1u;
        ctrl.req_queue_head = 2u;
        ctrl.req_queue[0].flags_override = kReqFlagMaster | kReqFlagPinExact;
        ctrl.req_queue[0].policy.bank_alpha[0] = 0.011f;
        ctrl.req_queue[1].flags_override = kReqFlagMaster | kReqFlagPinExact;
        ctrl.req_queue[1].policy.bank_alpha[1] = 0.022f;

        uint32_t hrs[3] = {2u, 0u, 0u}; // reset_epoch=2 (even), target_head=0, pub_seq=0 (even)
        uint32_t tail = 1u;
        uint32_t last_ep = 2u;
        SeqResolvedPolicy out{};

        // While non-reset publish holds pub_seq ODD, both sync and claim must fail closed without
        // advancing tail or modifying last_ep.
        hrs[2] = 1u;
        CHECK(!try_sync_req_queue_from_host_reset(&ctrl, &tail, hrs, &last_ep, &hrs[2]));
        CHECK(!claim_pinned_slot(&ctrl, &tail, kPinFlagPrefillFresh, 7u, out, hrs, &hrs[2], &last_ep));
        CHECK(tail == 1u && last_ep == 2u);

        // Once non-reset publish commits pub_seq EVEN (2), reset_epoch (2) is unchanged so tail stays
        // at 1 (NO spurious reset to target_head=0!) and claim reads slot 1 cleanly.
        hrs[2] = 2u;
        CHECK(try_sync_req_queue_from_host_reset(&ctrl, &tail, hrs, &last_ep, &hrs[2]));
        CHECK(tail == 1u && last_ep == 2u);
        CHECK(claim_pinned_slot(&ctrl, &tail, kPinFlagPrefillFresh, 7u, out, hrs, &hrs[2], &last_ep));
        CHECK(tail == 2u && last_ep == 2u && out.req_epoch == 7u);
        CHECK(std::fabs(out.bank_alpha[1] - 0.022f) < 1e-6f && out.bank_alpha[0] == 0.0f);

        // Reset epoch bumped mid-loop (after initial sync): claim_pinned_slot re-checks hrs[0] and
        // applies target_head=0 atomically before reading slot 0!
        ctrl.req_queue[0].policy.bank_alpha[2] = 0.033f;
        ctrl.req_queue_head = 1u;
        hrs[1] = 0u;
        hrs[0] = 3u; // ODD reset in progress
        CHECK(!claim_pinned_slot(&ctrl, &tail, kPinFlagPrefillFresh, 8u, out, hrs, &hrs[2], &last_ep));
        CHECK(tail == 2u && last_ep == 2u);
        hrs[0] = 4u; // EVEN reset committed
        CHECK(claim_pinned_slot(&ctrl, &tail, kPinFlagPrefillFresh, 8u, out, hrs, &hrs[2], &last_ep));
        CHECK(tail == 1u && last_ep == 4u && out.req_epoch == 8u);
        CHECK(std::fabs(out.bank_alpha[2] - 0.033f) < 1e-6f);

        // Empty queue after reset still commits reset epoch + tail without claiming.
        hrs[1] = 5u;
        hrs[0] = 6u;
        ctrl.req_queue_head = 5u;
        CHECK(!claim_pinned_slot(&ctrl, &tail, kPinFlagPrefillFresh, 9u, out, hrs, &hrs[2], &last_ep));
        CHECK(tail == 5u && last_ep == 6u);
    }

    // #65: Malformed/overflowing OCRV headers must be rejected by calc_ocrv_*_checked and inspect_ocrv_header.
    {
        // Valid minimal header with ood_rank == 0 and ood_rank == 16 must pass.
        OcrvHeader ok{};
        std::memcpy(ok.magic, "OCRV", 4);
        ok.R = 2u; ok.L = 4u; ok.D = 16u; ok.router_layer = 1u;
        ok.d_proj = 4u; ok.d_hid = 8u; ok.ood_rank = 0u;
        uint64_t nf = 0, fb = 0;
        CHECK(calc_ocrv_payload_floats_checked(ok, nf) && nf > 0u);
        CHECK(calc_ocrv_file_bytes_checked(ok, fb) && fb == sizeof(OcrvHeader) + nf * sizeof(float));
        ok.ood_rank = 16u;
        CHECK(calc_ocrv_payload_floats_checked(ok, nf) && calc_ocrv_file_bytes_checked(ok, fb));

        // ood_rank overflow (e.g. 0xFFFFFFFF) must fail closed even though uint64 wrap could match a tiny file!
        OcrvHeader bad_ood = ok;
        bad_ood.ood_rank = 0xFFFFFFFFu;
        CHECK(!calc_ocrv_payload_floats_checked(bad_ood, nf));
        CHECK(!calc_ocrv_file_bytes_checked(bad_ood, fb));
        CHECK(calc_ocrv_payload_floats(bad_ood) == 0u);
        CHECK(calc_ocrv_file_bytes(bad_ood) == 0u);

        // ood_rank > kMaxOodRank must fail closed.
        bad_ood.ood_rank = kMaxOodRank + 1u;
        CHECK(!calc_ocrv_payload_floats_checked(bad_ood, nf));
        CHECK(!calc_ocrv_file_bytes_checked(bad_ood, fb));

        // Excessive L and D (and overflowing R*L*D) must fail closed.
        OcrvHeader bad_l = ok;
        bad_l.L = kMaxLayers + 1u;
        CHECK(!calc_ocrv_file_bytes_checked(bad_l, fb));
        OcrvHeader bad_d = ok;
        bad_d.D = 0xFFFFFFFFu;
        CHECK(!calc_ocrv_file_bytes_checked(bad_d, fb));

        // Write overflowing header to a temp file and verify inspect_ocrv_header rejects it
        // both with verify_file_size=false and verify_file_size=true.
        const std::string tmp_path = "/tmp/test_r4_bad_ocrv.bin";
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        CHECK(f != nullptr);
        OcrvHeader file_bad = ok;
        file_bad.ood_rank = 0xFFFFFFFFu;
        CHECK(std::fwrite(&file_bad, 1, sizeof(file_bad), f) == sizeof(file_bad));
        std::fclose(f);
        OcrvHeader parsed{};
        std::string err;
        CHECK(!inspect_ocrv_header(tmp_path, &parsed, &err, false));
        CHECK(!inspect_ocrv_header(tmp_path, &parsed, &err, true));
        std::remove(tmp_path.c_str());
    }
}

int main() {
    check_fixloop_r1_regressions();
    check_fixloop_r2_regressions();
    check_fixloop_r4_regressions();
    check_p01_seq_tracker();
    check_proto_winner_gates();
    check_mid_decode_outcome_reasons();
    check_mid_decode_stride_monotonic();
    check_soft_gate();
    auto c = make_controller();
    auto rp = running(c);
    CHECK(!allow_shared_moe_bias(&c));
    CHECK(skip_early_steering(c, rp, 0) && skip_early_steering(c, rp, 1));
    CHECK(!skip_early_steering(c, rp, 2));
    CHECK(apply_dynamic_heads_to_seq(rp, &c, ood, 14, false, 1, 1.0f));
    check_stock(rp, c);

    // Reusing the slot starts a new decision. An in-domain prediction keeps
    // sigmoid attenuation, base blend, inactive governors and the MetaHead.
    copy_route_to_seq(c.policies[kRouteBypass], rp);
    CHECK(skip_early_steering(c, rp, 3));
    CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, false, 1, 1.0f));
    CHECK(sequence_enabled(rp.pin_flags, true));
    const float gate = 1.0f / (1.0f + std::exp(-5.0f));
    const float expected = gate * (0.35f * 0.01f + 0.65f * 0.04f);
    CHECK(std::fabs(rp.bank_alpha[0] - expected) < 1e-6f);
    CHECK(std::fabs(rp.bank_alpha[4] - gate * 0.020f) < 1e-6f);
    CHECK(std::fabs(rp.bank_alpha[5] - gate * 0.095f) < 1e-6f);
    CHECK(rp.bank_alpha[3] > 0.0f);
    CHECK(apply_dynamic_heads_to_seq(rp, &c, ood, 14, true, 16, 1.0f));
    check_stock(rp, c); // OOD wins even before the minimum mid-decode age.

    rp = running(c);
    CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, false, 1, 1.0f, true));
    check_stock(rp, c); // The pack rejects an otherwise perfect prototype match.

    c.hopfield_energy_thr = -1.0f;
    rp = running(c);
    CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, false));
    check_stock(rp, c); // Inclusive threshold.
    c.hopfield_energy_thr = 0.0f;
    rp = running(c);
    CHECK(apply_dynamic_heads_to_seq(rp, &c, ood, 14, false));
    CHECK(sequence_enabled(rp.pin_flags, true)); // Energy gate explicitly disabled.

    for (float x : {0.0f, 1e-8f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        const float invalid[kProjDim] = {x};
        rp = running(c);
        CHECK(apply_dynamic_heads_to_seq(rp, &c, invalid, 14, false));
        check_stock(rp, c);
    }

    c = make_controller();
    c.hopfield_n_protos = 0;
    rp = running(c);
    CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, false));
    check_stock(rp, c);

    c = make_controller();
    c.alpha_head_enabled = 0;
    c.alpha_head_blend = 0.0f;
    rp = running(c);
    CHECK(apply_dynamic_heads_to_seq(rp, &c, ood, 14, false));
    check_stock(rp, c); // A MetaHead-only policy also needs the energy gate.

    // Both drift gates can reject a valid match after a topic change.
    c = make_controller();
    c.hopfield_K[0][0] = 0.0f;
    c.hopfield_K[0][1] = 1.0f;
    for (uint32_t flag : {0u, kFlagHydraVmfGate}) {
        c.flags |= flag;
        rp = running(c);
        rp.p0_proj[0] = 0.0f;
        rp.p0_proj[1] = -1.0f;
        CHECK(apply_dynamic_heads_to_seq(rp, &c, ood, 14, true, 4096, 1.0f));
        check_stock(rp, c);
    }

    c = make_controller();
    rp = running(c);
    rp.pin_flags = kPinFlagPinned | kReqFlagMaster | kReqFlagPinExact;
    CHECK(!skip_early_steering(c, rp, 0));
    CHECK(!apply_dynamic_heads_to_seq(rp, &c, ood, 14, false, 1, 1.0f, true));
    CHECK(sequence_enabled(rp.pin_flags, false) && rp.bank_alpha[5] == 0.095f);
    rp.pin_flags |= kReqFlagAlphaHead;
    CHECK(apply_dynamic_heads_to_seq(rp, &c, id, 14, false));
    CHECK(!apply_dynamic_heads_to_seq(rp, &c, id, 14, true, 5000));
    CHECK(apply_dynamic_heads_to_seq(rp, &c, ood, 14, true, 5000));
    check_stock(rp, c);

    c.router_mode = kRouterContinuous;
    rp = running(c);
    CHECK(allow_shared_moe_bias(&c) && !skip_early_steering(c, rp, 0));
    CHECK(!apply_dynamic_heads_to_seq(rp, &c, ood, 14, true, 4096));
    CHECK(sequence_enabled(rp.pin_flags, true) && rp.bank_alpha[5] == 0.095f);
}
