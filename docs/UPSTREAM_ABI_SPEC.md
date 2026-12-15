# Proposed Upstream Radiance ABI Extensions for Out-of-Tree CAST Plugins

## Purpose

`RadianceOpenCast` (`opencast.so`) targets unmodified Stock Radiance 2.7.0 – 2.9.0+ (ABI-49 / ABI-50) by overriding the six CAST / token-gate kernel ops (`hc_cast_route`, `hc_cast_add`, `hc_token_gate_eval`, `hc_token_gate_add`, `hc_cast_tgate_add`, `hc_token_gate_pid`).

> [!NOTE]
> **Status Update (`RadianceOpenCast v6.4.0`):** All six capabilities originally proposed in this specification are now **100% implemented out-of-tree inside `RadianceOpenCast v6.4.0`** with zero patches to Stock Radiance 2.7.0 – 2.9.0+. This document is retained as an architecture reference documenting both the out-of-tree `v6.4.0` mechanisms and the optional upstream ABI hints (such as `PIO("layer_idx")`, which `v6.4.0` already probes automatically when present).

Originally, this document specified **six small, strictly optional, backwards-compatible ABI extensions** (all `RAD_OPTIONAL` parameters or `optional = 1` operands with zero-default behavior) designed for **capability detection**:

```cpp
// Plugin stays 100% ABI-49 backwards-compatible on Stock Radiance 2.7.0
// and automatically enables extended behavior when the engine provides
// the optional parameters/operands.
if (api_version >= 50 && opt_t(a, kOptSlotIds) != nullptr) {
    // Extended path
} else {
    // Existing ABI-49 path (unchanged)
}
```

Existing `.ocast` v1/v2 bundles and `.gguf`+`.json` control vectors continue to work identically with zero format breakage.

---

## 1. Explicit `layer_idx` Parameter on All CAST / Projection Ops (High Priority)

- **Current ABI-49 limitation:** `RadParamSpec` for `hc_cast_route`, `hc_cast_add`, `hc_token_gate_eval`, `hc_token_gate_add`, `hc_cast_tgate_add`, and `hc_project` does not include the transformer layer index. `opencast_plugin.cpp` must infer layer indices during `init()` via a mutable cursor heuristic (`M <= last_M`), which is fragile under single-band builds, graph re-initialization, or mixed layer types.
- **Proposed addition:** Add `PIO("layer_idx")` (`RAD_P_INT`, `RAD_OPTIONAL`, default `-1`) to all six CAST/projection op schemas.
- **Compatibility:** If absent (`-1`), plugins fall back to existing cursor behavior; if present (`>= 0`), plugins bind per-layer `.ocast` tensors deterministically.
- **Out-of-tree resolution (`v6.4.0`):** Implemented via lock-free O(1) `LayerStrideTable` pointer-stride arithmetic in `launch()` (`cv->dir` owner-tagged by `cv->cast_rmap`; `cv->tgate_dir` calibrated directly from `gcfg_ptr + align64(n_gates * 20)` during `hc_token_gate_eval` with min-pointer fallback), plus automatic `PIO("layer_idx")` detection when supplied.

---

## 2. Domain-Checked `cast_think_exit_bias` Op Registration (High Priority)

- **Current ABI-49 limitation:** Think-exit logit biasing currently relies on ad-hoc `dlsym("r4d_cast_think_exit_bias")`, which bypasses Radiance's `RAD_DOMAIN_DEVICE` vs `RAD_DOMAIN_HOST` op dispatch check and risks binding a host symbol to a device pointer (or vice versa) when plugins are loaded in mixed orders.
- **Proposed addition:** Register `cast_think_exit_bias` as a standard Radiance op with explicit `RAD_DOMAIN_DEVICE` and `RAD_DOMAIN_HOST` implementations:
  - Operands: `logits` (`RAD_OPD_INOUT`), `row_gates` (`RAD_OPD_IN`), `bias_cfg` (`RAD_OPD_IN`, optional)
  - Params: `M`, `vocab`, `n_gates`, `dtype`, `PIO("think_close_token_id")`
- **Compatibility:** Purely additive op; engines without it keep existing fallback behavior.
- **Out-of-tree resolution (`2.9.0` + `v6.2.2`):** Radiance `2.9.0` added the domain-checked `sample_logit_bias` op upstream, and `src/exports.cpp` exports `r4d_cast_think_exit_bias` strictly under `#if defined(OCAST_WITH_HIP)` so host-only builds never shadow device pointers.

---

## 3. Optional `slot_ids`, `dir2`, and Conditional Probe State on `hc_project` (Rank-2 & Split-Layer Dual-Probe Conditional Steering)

- **Current ABI-49 limitation:** Stock `hc_project` only passes `(h, v, on)` where `on[r]` carries `0 / +sw / -sw`. It does not pass sequence slot IDs, a second orthogonal direction (`dir2`), persistent per-slot conditional probe state (`cond_state`), or a second probe layer (`condition_layer2`). As a result, out-of-tree plugins cannot implement:
  - **Rank-2 orthogonal projection** (`h <- h - proj(h, d1) - proj(h, d2)` in FP64) for sharper suppression/steering; or
  - **Dual-mode / split-layer conditional latching** (evaluating a probe at `condition_layer` and/or `condition_layer2` with cross-layer OR-latching that persists cleanly from prefill into decode).
- **Proposed additions to `hc_project`:**
  - Optional params: `PIO("layer_idx")`, `PIO("max_slots")`, `PIO("cond_mode")` (`0 = unconditional`, `1 = single_probe`, `2 = dual_probe_or`), `PFO("cond_thresh")`, `PFO("cond_thresh2")`.
  - Optional operands (`optional = 1`): `slot_ids` (`I32 [M]`), `dir2` (`F32/BF16 [hc, n]`), `cond_tbl` (`F32/BF16`), `cond_state` (`I8/I32 [max_slots]`, `RAD_OPD_INOUT`).
  - Scheduler support: allow an optional `condition_layer2` entry in the control-vector metadata so the engine schedules a probe-only `hc_project` at `condition_layer2` before the first steered layer.
- **Compatibility:** When optional operands are null / `cond_mode == 0`, `hc_project` executes the exact existing Rank-1 unconditional path.
- **Out-of-tree resolution (`v6.4.0`):** Implemented directly across the scheduled CAST & token-gate ops via `mode == 5` (`"subspace_project"` / `"subspace_project_norm"`, projecting out up to `r <= 8` directions per stream in FP64 using `lowrank.u.<l>` / `direction.<l>` and `tgate.dir.g<g>.<l>` + Rank-2 `tgate.dir2.g<g>.<l>`) and split-layer dual-probe conditional latching (`"cond_probe": true` gates evaluated on the final prefill token `phase == 1` into `d_slot_cond_latch[slot]`, gating decode `require_cond_latch` experts and gates via `"cond_mode": "or" | "and"`).

---

## 4. Committed-Token Tap & Rollback Signal (On-Policy Soft-Shield EMA + Hysteresis)

- **Current ABI-49 limitation:** Token-level smoothed steering (exponential moving average + hysteresis latch driven by a tap layer's hidden states) must advance **only on committed tokens**, rewind cleanly when speculative decoding rejects draft tokens, and reset when a sequence slot is recycled (`ctx_len == 0`). Kernel plugins currently have no tap-buffer or commit/rollback lifecycle hook.
- **Proposed additions:**
  - Optional tap op or optional `tap_out` operand (`RAD_OPD_OUT`, `optional = 1`) at a configurable `tap_layer` writing per-row pooled projections to a slot-indexed device buffer (`[max_slots, n_probes]`).
  - Optional `slot_ids` (`I32 [M]`) + `row_flags` (`U32 [M]`, bit 0 = `IS_COMMITTED`, bit 1 = `IS_RESET_SLOT`, bit 2 = `IS_DRAFT_SPEC`) passed to `hc_token_gate_eval` / `hc_cast_tgate_add`, plus a tiny rollback callback `on_slot_rollback(slot_id, accepted_tokens)` on slot state transitions.
- **Compatibility:** Strictly opt-in (`tap_layer < 0` or null `tap_out` disables the hook at zero cost).
- **Out-of-tree resolution (`v6.4.0`):** Implemented inside `hc_token_gate_pid` using Radiance's SpecDec-rollback-exact `accepted_len[slot]` (`prev_idx = clamp(n_acc - 1, 0, pid_hist - 1)` into `d_slot_ema_hist[slot, gate, idx, {ema, latch}]`) for per-gate `ema_alpha` smoothing and Schmitt-trigger hysteresis (`hyst_tau_on`, `hyst_tau_off`), with `ocast_cli.py emit-shim` auto-injecting a no-op `pid` when EMA/hysteresis is configured without PID.

---

## 5. Per-Row Structural Guard Flags (`has_tools`, `has_grammar`, Code-Fence / Tool-Call Suspension)

- **Current ABI-49 limitation:** Steering vectors that improve free-form reasoning or prose can interfere with strict tool-call JSON schemas or fenced code blocks. Out-of-tree kernel plugins receive neither per-request tool/grammar metadata (`has_tools`, `has_grammar`) nor decoded token boundaries (` ``` `, `<tool_call>`).
- **Proposed addition:** Pass an optional `row_guard_flags` (`U32 [M]`, `optional = 1`) operand to `hc_cast_route`, `hc_cast_add`, `hc_token_gate_eval`, and `hc_cast_tgate_add`:
  - `bit 0`: `RAD_GUARD_HAS_TOOLS` (request declares tool definitions)
  - `bit 1`: `RAD_GUARD_HAS_GRAMMAR` (request has an active grammar / JSON schema constraint)
  - `bit 2`: `RAD_GUARD_IN_CODE_FENCE` (sequence is currently inside a markdown code fence)
  - `bit 3`: `RAD_GUARD_IN_TOOL_CALL` (sequence is currently emitting a `<tool_call>` payload)
- **Compatibility:** If `row_guard_flags == nullptr`, all guards default to `0` (existing behavior). Each `.ocast` profile/expert can opt into respecting specific guard bits via its JSON policy.
- **Out-of-tree resolution (`v6.4.0`):** Implemented via `OCAST_GUARD_*` request tickets in zero-copy `RouteTelemetryShared` (`extract_request_guard_flags_json` detecting `HAS_TOOLS`, `HAS_GRAMMAR`, 4-bit turn context, and `FORCE_CLOSE_HINT` in the embedded/sidecar TTC gateway) latched into `d_slot_guard_flags[slot]` during `hc_cast_route` (`cast.expert_guard_suspend_mask`, per-gate `guard_suspend_mask`), paired with cross-gate multiplicative inhibition (`inhibit` / `inhibit_matrix` -> `d_gate_inhibit`).

---

## 6. Factorized Dual-Slot Routing & 4-Bit Turn Context (Multi-Turn / Think-vs-Output Steering)

- **Current ABI-49 limitation:** `seq_route` currently stores a single `[max_slots]` route per sequence, and kernel plugins cannot distinguish thinking tokens from final-answer tokens or detect tool-error turns from chat history.
- **Proposed additions:**
  - Allow optional `route_slots = 2 * max_slots` (`PIO("dual_slot_route")`, default `0`) so slot `s` carries separate `THINK_ROUTE` (`seq_route[2*s]`) and `OUTPUT_ROUTE` (`seq_route[2*s + 1]`) indices, selected via `row_guard_flags` bit `4` (`RAD_GUARD_IN_THINK`).
  - Optional 4-bit `turn_ctx` (`U8 [M]`, `optional = 1`) populated by the chat-template parser (`bit 0 = multi_turn`, `bit 1 = has_tool_result`, `bit 2 = has_tool_error`, `bit 3 = user_turn_boundary`).
  - Optional per-slot `force_close_hint` scalar (`F32 [max_slots]`) read by the sampler when a plugin signals a turn-adaptive think-close condition.
- **Compatibility:** When `dual_slot_route == 0` and `turn_ctx == nullptr`, `seq_route` remains `[max_slots]` with identical ABI-49 layout and zero overhead.
- **Out-of-tree resolution (`v6.4.0`):** Implemented via optional `router.think_w` (`[n_routes, hc, E]`), `router.think_mu`, and `cast.think_router_bias` evaluated in `hc_cast_route` and latched into internal `d_slot_think_route[slot]` (active on `phase == 2 || 3` across `hc_cast_add`, `hc_cast_tgate_add`, and `hc_token_gate_pid` `think_exit_by_route`) while `seq_route[slot]` steers `phase == 4` final answers, plus `OCAST_GUARD_FORCE_CLOSE_HINT` turn-adaptive think-exit ramping.

---

## Summary Priority Table

| # | Extension | Primary Benefit | Status (`Radiance 2.7.0–2.9.0+` / `RadianceOpenCast v6.4.0`) | ABI-49 Backwards Compatible? |
| --- | --- | --- | --- | :---: |
| 1 | `layer_idx` (`RAD_OPTIONAL`) | Eliminates fragile `M <= last_M` layer cursor | **Resolved out-of-tree in `v6.4.0`** (`LayerStrideTable` pointer-stride arithmetic + optional `PIO("layer_idx")`) | **Yes** |
| 2 | Domain-checked `cast_think_exit_bias` op | Eliminates cross-domain `dlsym` CPU/GPU pointer hazard | **Resolved upstream in Radiance `2.9.0`** (`sample_logit_bias`) + `#ifdef OCAST_WITH_HIP` guard in `exports.cpp` | **Yes** |
| 3 | `hc_project` `slot_ids` + `dir2` + `cond_state` | Unlocks Rank-`r` orthogonal projection & dual-probe conditional latching | **Resolved out-of-tree in `v6.4.0`** (`mode == 5` FP64 `subspace_project` + split-layer `cond_probe` / `require_cond_latch`) | **Yes** |
| 4 | Tap hook + commit/rollback `row_flags` | Unlocks spec-decode-safe EMA + hysteresis soft-shielding | **Resolved out-of-tree in `v6.4.0`** (rollback-exact `d_slot_ema_hist` EMA + Schmitt-trigger hysteresis in `hc_token_gate_pid`) | **Yes** |
| 5 | `row_guard_flags` (`tools`/`grammar`/`fence`/`tool_call`) | Unlocks zero-overhead tool-schema & structural steering guards | **Resolved out-of-tree in `v6.4.0`** (`OCAST_GUARD_*` slot tickets + `d_gate_inhibit` cross-gate inhibition) | **Yes** |
| 6 | Dual-slot `seq_route` + 4-bit `turn_ctx` | Unlocks factorized think/output routing & multi-turn awareness | **Resolved out-of-tree in `v6.4.0`** (`router.think_w` -> `d_slot_think_route` + 4-bit turn context & `FORCE_CLOSE_HINT`) | **Yes** |
