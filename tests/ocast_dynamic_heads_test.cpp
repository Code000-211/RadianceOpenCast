#include "ocast_dynamic_heads.h"
#include "ocast_seq_tracker.h"

#include <cmath>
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

int main() {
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
