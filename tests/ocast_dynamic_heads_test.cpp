#include "ocast_dynamic_heads.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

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

int main() {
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
