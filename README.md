# RadianceOpenCast (`v7.0.0`)

Standalone out-of-tree **OpenCAST v7.0** kernel plugins (`opencast.so` for `.ocast` v1/v2/v3 + **`opencast_tap.so`** for universal **Protocol v4 `.ocrv`** & `LiveCtrlBlock`), zero-dependency C++17 **Live System-1 & Multi-Stream TTC Gateway** (`ocast-ttc-proxy`), and `.ocast` CLI for **unmodified Stock Radiance 2.7.0 – 2.13.0+**.

## What's New in `v7.0.0`

- **Protocol v4 `.ocrv` GPU Steering Plugin (`opencast_tap.so`, `src/opencast_tap_v4.hip`, `src/ocrv_protocol.h`):**
  - Built when ROCm/HIP is available (`-DOPENCAST_BUILD_TAP=ON -DOPENCAST_GPU_TARGETS=gfx1201`). Wraps Radiance `wres` + MoE router kernels (`libr4d_nemochonk.so` via `OPENCAST_REAL_NEMO_SO`, supporting `nemochonk-nano-95b-v1-next` `hc_streams=3` and compatible `wres` models) with **zero base-weight modifications**.
  - **18-Bank `.ocrv` Pack + 32 KB `LiveCtrlBlock` (`live_ctrl.bin`):** Zero-reload `~5 ms` hot-swap, **40-Output Continuous Dynamic Mid-Decode Controller (`alpha_head` + `meta_head`)**, **`H1 MuDec-OOD` Gate**, **Thinking Brake (`B4`) + Loop Escape (`B5`)**, and atomic per-request **`RequestPolicyQueue[16]`** GPU batch isolation.
- **Native Zero-Dependency C++17 System-1 Live Gateway (`ocast-ttc-proxy --live-ctrl <live_ctrl.bin>`, `src/ocast_v7_gateway.cpp`):**
  - **Drop-in OpenAI HTTP/SSE proxy** with zero Python dependencies!
  - **Full `--no-cap` (unlimited) support**, **Creative Stock-Bypass** (pins `master_enable=OFF` into `live_ctrl.bin`'s `RequestPolicyQueue[16]` on creative prose/poems/acrostics), **Unlimited Brake Ramp Scaling (`40k..72k`, `cap_decay 120k..160k`)**, **Cost-Aware DEER+EAT early exit** (`arXiv:2504.15895` + `2604.00018` + `2606.30852`), **`s1` Budget Forcing** on capped requests (`arXiv:2501.19393`), and **15s SSE Keepalives**.
- **Dual-Depth Early Prefill Router Probe (`v6.5.1` in `opencast.so`):**
  - Evaluates an optional early prefill probe (`early_layer`, `early_probe_gate`) in `hc_token_gate_eval` to enrich `hc_cast_route` while remaining 100% backward-compatible with all existing `.ocast` v1/v2/v3 bundles.

### Which Mode Should I Use?

| Bundle Format | Radiance Plugin | Optional Proxy / Gateway Command |
| :--- | :--- | :--- |
| **Protocol v4 `.ocrv` + `live_ctrl_*.bin`** *(e.g. `nemochonk-nano-95b-v1-next`)* | **`opencast_tap.so`** | `./build/ocast-ttc-proxy --live-ctrl live_ctrl_03da00.bin --listen 127.0.0.1:8200 --backend 127.0.0.1:8098` |
| **Classic `.ocast` v1/v2/v3** *(e.g. Qwen4, Gemma4, HY4)* | **`opencast.so`** | Embedded via `plugin-options.opencast.ttc-port: 8081` or `./build/ocast-ttc-proxy --bundle control-vector.ocast` |

### Hopfield OOD behavior in `opencast_tap.so`

With `router_mode = 3`, a pack OOD decision, an invalid projection, or energy `E >= hopfield_energy_thr` disables steering for that sequence until its next request. The energy threshold is active below `-1e-4`. For lower energies, the sigmoid scales each bank’s full target after blending, including base-only rows, B4 and B5. The EMA then mixes this target with the prior state. The saved base and existing EMA keep their scale. MetaHead changes interpolate from their base settings with the same confidence, which also scales absolute ablation, phase, PI and pulse targets. A missing prototype set also disables steering. A fixed request with `pin_exact_policy=true` and `allow_alpha_head=false` explicitly bypasses Hopfield routing.

The tap defers early ablation until routing and disables the optional batch-wide MoE bias in this mode because one shared bias cannot exclude an individual sequence. During generation a rejected energy or drift check clears the current policy, including governors and EMA state. This stops further steering without undoing previous tokens or KV-cache changes. The proxy’s budget and early-exit options operate separately.

### Quickstart: Protocol v4 `.ocrv` + System-1 Proxy (`v7.0.0`, Zero Python)

1. **Build `opencast_tap.so` (requires ROCm/HIP) and `ocast-ttc-proxy`, then install `opencast_tap.so` into your Radiance `kernels/` directory:**

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -Dradiance_DIR=/path/to/radiance/build/lib/cmake/radiance \
  -DOPENCAST_GPU_TARGETS=gfx1201   # match your AMD GPU arch (e.g. gfx1100, gfx1201)
cmake --build build -j
cp build/opencast_tap.so "$RADIANCE_HOME/kernels/opencast_tap.so"
```

2. **Configure Radiance (`serve.yaml`)** to load `opencast_tap` ahead of `libr4d*` (do not also list `libr4d_nemochonk` separately — `opencast_tap` wraps it via `OPENCAST_REAL_NEMO_SO`; keep `tp-wire: exact` + `kv-cache-dtype: bf16` for lossless accuracy):

```yaml
server:
  host: "127.0.0.1"
  port: 8098
  kernels: "opencast_tap,libr4d_heph,libr4d,libgeneric,libavx,ktqi,spechub"
```

3. **Start Radiance** with your `.ocrv` vector pack, the path to your wrapped `libr4d_nemochonk.so`, and a writable per-user 32 KB `live_ctrl.bin` path:

```bash
cp live_ctrl_03da00.bin /tmp/live_ctrl_${USER}.bin
export OPENCAST_REAL_NEMO_SO="$RADIANCE_HOME/kernels/libr4d_nemochonk.so"   # default: /plugins/kernels/libr4d_nemochonk.so
export OPENCAST_ROUTER_PACK=/path/to/nemochonk-nano-95b-v1-next-18bank.ocrv
export OPENCAST_LIVE_CTRL=/tmp/live_ctrl_${USER}.bin
radiance --config serve.yaml
```

4. **Start the zero-dependency C++17 System-1 Proxy** pointing at the **exact same** `live_ctrl.bin`:

```bash
./build/ocast-ttc-proxy \
  --live-ctrl /tmp/live_ctrl_${USER}.bin \
  --model nemochonk-nano-95b-v1-next \
  --listen 127.0.0.1:8200 \
  --backend 127.0.0.1:8098
```

5. **Point any OpenAI client or benchmark at `http://127.0.0.1:8200/v1`:**
   - **Unlimited (`--no-cap`) requests** automatically scale GPU brake ramps (`40k..72k`, `cap_decay 120k..160k`), keep **`Cost-Aware DEER+EAT`** and **`Creative Stock-Bypass`** active, and emit **15-second SSE keepalives** so long reasoning traces never time out.
   - **Capped requests (`max_tokens >= 4096`)** also enable **`s1` Budget Forcing** at 84% thinking budget to prevent mid-thought cutoffs.
   - **Per-request GPU batch isolation:** Each request atomically enqueues its policy into `live_ctrl.bin`'s `RequestPolicyQueue[16]` (`~5 ms` watcher thread), so creative prompts run pure Stock (`master_enable=OFF`) without affecting concurrent coding/math requests in the same GPU batch.
   - **Live health & stats:** `curl http://127.0.0.1:8200/health`
   - **Toggle flags:** `--no-deer`, `--no-s1`, `--no-creative-bypass`, or `--v7-proxy-only` (run DEER+EAT/s1 without `live_ctrl.bin` IPC).

> For coding agents & contributors: see [`AGENTS.md`](AGENTS.md) for exact ABI invariants, `RequestPolicyQueue[16]` handoff rules, and build/test verification steps.

---

RadianceOpenCast also keeps 100% of the classic OpenCAST v6.2–v6.5 stack—**Multi-View Bottleneck SiLU Residual-MLP Routing (`router.mlp_*`)**, **Top-2 Orthogonal Geodesic Soft-Blending (`soft_topk = 2`)**, **Reasoning-Difficulty Value-Head (`router.mlp_val_w` `<think>` unstarvation & TTC difficulty gating)**, **Low-Rank (`r=4`) conditional geodesic steering**, **FP64 orthogonal-residual geodesic rotation & `mode == 5` FP64 subspace orthogonal projection**, **split-layer dual-probe conditional latching**, **SpecDec-rollback-exact EMA + Schmitt-trigger hysteresis**, **structural tool/JSON-schema guards & cross-gate inhibition**, **factorized dual think-vs-answer routing**, **Multi-Prototype (`K=4`) per-token behavioral gates**, **`>64k`/OOD long-context attenuation**, **periodic residual loop-breaking**, **per-route `think_exit_by_route` budgets**, and **3-Stream Parallel Decode + DeepConf `W=2048` + Focused Differential Judge TTC**—for unmodified Stock Radiance with zero Radiance source patches.

## Key Features

- **Single-File `.ocast` v1/v2 Binary Format**: Self-contained container with a 64-byte header, embedded UTF-8 Policy JSON, 256-byte aligned tensor payloads (`F32`/`F16`/`BF16`), optional v2 per-stream `exp.rho` / `exp.stream_scale` / `gate.rho` / `gate.stream_scale` tensors, `think_exit_by_route` & `multi_stream_ttc` policies, and a mandatory 32-byte raw SHA-256 EOF trailer verified before trusting any field.
- **Low-Rank `r=4`, FP64 Orthogonal Geodesic (`mode == 3/4`), & `v6.4.0` FP64 Subspace Projection (`mode == 5`)**: Per-stream (`hc >= 1`, e.g. Qwen4 `hc=4`) conditional geodesic steering, singularity-free FP64 orthogonal-residual SLERP rotation, and `mode == 5` (`subspace_project` / `subspace_project_norm`) FP64 multi-direction subspace orthogonal projection (`r <= 8` expert basis vectors via `lowrank.u.<l>` or Rank-2 gate projection via `tgate.dir2.g<g>.<l>`).
- **`v6.5.0` Multi-View Bottleneck SiLU Residual-MLP Router, Top-2 Geodesic Soft-Blending & Reasoning-Difficulty Value-Head (`cast.ml_router`, `kFlagV65MlRouter = 1 << 5`)**:
  - **Multi-View Bottleneck SiLU Residual-MLP (`hc_cast_route`)**: Projects final (`z_last`) and recency-weighted context (`z_ctx`, `ctx_samples <= 16`) prefill representations through a shared supervised-SVD bottleneck `router.mlp_p` (`[d_proj <= 64, hc, E]`), evaluates a 2-layer SiLU Residual-MLP (`router.mlp_w1`/`b1` `[d_hid <= 128, 2*d_proj]`, `router.mlp_w2`/`b2` `[n_routes, d_hid]`), and adds non-linear cross-stream residual logits to the calibrated linear router `router.w`.
  - **Top-2 Orthogonal Geodesic Soft-Blending (`soft_topk = 2`)**: Replaces destructive tie-crash `min_margin` abstention with `min_active_score` and latches secondary route + softmax weight `(1 - w_2, w_2)` when `p_2 >= soft_min_prob`, applying both active orthogonal Answer-phase experts sequentially in FP64 geodesic registers with single BF16 rounding and exact residual norm preservation.
  - **Learned Reasoning-Difficulty Value-Head (`router.mlp_val_w`, `val_bias`)**: Predicts `q_hard = sigmoid(val_w · u + val_b)` on GPU during prefill, penalizing short-budget routes (`concise_direct`, `anti_overthink`) on hard STEM/coding prompts, dynamically unstarving `<think>` caps in `hc_token_gate_pid`, suppressing `<think>` `anti_overthink` when `q_hard >= unstarve_hard_threshold`, and publishing `difficulty_q` + `blend_route2`/`blend_w2_q` in zero-copy `RouteTelemetryEvent` for optional `ttc_min_difficulty` single-stream fast-pathing.
- **`v6.4.0` Deterministic `LayerStrideTable`, Dual-Probe Latch, Rollback-Exact EMA/Hysteresis, Structural Guards & Dual Think/Answer Router**:
  - **Lock-Free O(1) `LayerStrideTable`**: Deterministically resolves per-layer `.ocast` tensors from Stock Radiance's contiguous `cv->dir` / `cv->tgate_dir` device pointers (plus optional `PIO("layer_idx")`), eliminating `M <= last_M` cursor fragility.
  - **Split-Layer Dual-Probe Conditional Latching**: `cond_probe` gates evaluate on the final prefill token (`phase == 1`) into per-slot `d_slot_cond_latch`, gating decode experts and gates (`require_cond_latch`, `cond_mode: "or" | "and"`).
  - **SpecDec-Rollback-Exact EMA + Schmitt-Trigger Hysteresis**: Per-`(slot, gate)` `ema_alpha` smoothing and `hyst_tau_on` / `hyst_tau_off` latching indexed by `accepted_len` inside `hc_token_gate_pid` (`emit-shim` auto-injects a no-op `pid` when needed).
  - **Structural Tool/Grammar Guards & Cross-Gate Inhibition**: Gateway `OCAST_GUARD_*` request tickets (`HAS_TOOLS`, `HAS_GRAMMAR`, 4-bit turn context, `FORCE_CLOSE_HINT`) suspend specified experts/gates on strict tool/JSON-schema turns, while `inhibit` / `inhibit_matrix` multiplicatively suppresses conflicting behavioral gates across bands.
  - **Factorized Dual Think-vs-Answer Routing**: Optional `router.think_w` / `router.think_mu` / `cast.think_router_bias` latches a dedicated `<think>` route (`phase == 2 || 3`) separate from the `phase == 4` answer route (`seq_route`).
- **Multi-Prototype `K=4` Per-Token Gates (`stream_mean_cos`)**: Evaluates `score_g = max_k mean_s cos(h_s - mu_s, c_{g,k,s})` across valid Hyper-Connection streams, driving smooth ramp + leaky-PID loop braking without loud-stream dominance.
- **`v6.3.0` Kernel-Level `think_exit_by_route` + `>64k`/OOD Attenuation + Residual Loop-Breaker**: Enforces per-route `min_think_tokens`, `max_think_tokens`, `pid_threshold`, and `pid_full` directly inside `hc_token_gate_pid` (e.g. `128..512` tokens on `concise_direct` vs. uncapped deep reasoning on `python_backend` / `math_formal`), while maintaining an isolated unpolluted leaky-PID state for `row_gates`, smooth `64k..192k` context attenuation, and a rollback-exact 128-entry periodic residual `<think>` loop-breaker (`p = 1..20`).
- **`v6.3.0` Out-of-Tree Multi-Stream TTC Gateway (Embedded via `plugin-options:` or Standalone `ocast-ttc-proxy`)**:
  - **Zero-Sync Layer-15 GPU Route Telemetry**: `hc_cast_route` publishes latched prefill routes via mapped zero-copy memory (`hipHostMallocMapped`, 0 allocs / 0 syncs in `launch()`), giving 0% overhead single-stream SSE/JSON pass-through on light routes (`concise_direct`, `tool_calling_json`, `translation_editing`, `structured_format`).
  - **3-Stream Parallel Decode + DeepConf `W=2048` + Focused Differential Judge**: Adaptive late-forking (`trigger_think_tokens` / `math_trigger_think_tokens`), parallel sibling fan-out on Radiance's shared KV prefix cache (`diverse_branches`), Python syntax sanity filtering, DeepConf `W=2048` ranking & outlier pruning, canonical `\boxed{}` / MC / AST unanimous & majority fast-exit, and TP-safe kernel-level `JudgePinTicket` (`pin_parent_route` + `phase == 4` answer-steering skip) on the 4th-stream differential judge.
- **Zero-Sync HIP & Host Reference Kernels**: Self-contained HIP (`gfx11`/`gfx12`) and C++17 host kernels (`priority = 200`, `6` schemas, `12` kernels, `5` `plugin-options`).

## Building Against Stock Radiance 2.7.0+

```bash
# Option A: using an installed Radiance CMake package
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -Dradiance_DIR=/path/to/radiance/build/lib/cmake/radiance
cmake --build build -j

# Option B: pointing directly to a Radiance 2.7.0 source tree
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DRADIANCE_SRC_DIR=/path/to/radiance
cmake --build build -j

# Run standalone unit tests
ctest --test-dir build --output-on-failure
```

This produces `build/opencast.so`, `build/opencast_tap.so` (when ROCm/HIP is available), the standalone TTC/System-1 proxy `build/ocast-ttc-proxy`, and the test binary `build/ocast_plugin_test`.

## Drop-In Usage with Unmodified Stock Radiance 2.7.0 – 2.13.0+

1. Copy `build/opencast.so` into your Radiance `kernels/` directory (e.g., `$RADIANCE_HOME/kernels/opencast.so`).
2. Generate the lightweight Stock Radiance GGUF+JSON shim from your `.ocast` bundle (this tells stock Radiance to schedule the CAST/token-gate ops in the graph while `opencast.so` uploads and runs the full CAST v6.5.1 tensors and per-route `think_exit_by_route` budgets on GPU):

```bash
# Native CAST v4 .ocast bundle -> Stock Radiance GGUF+JSON shim:
python3 python/ocast_cli.py emit-shim control-vector.ocast -o control-vector.shim.gguf

# Or losslessly convert a CAST v3 GGUF+JSON bundle (qfn / 27b / inkling / etc.) to .ocast + shim in one step:
python3 python/ocast_cli.py from-gguf control-vector.gguf -o control-vector.ocast --emit-shim control-vector.shim.gguf
```

3. Configure `opencast` directly in `serve.yaml` via Radiance's native `plugin-options:` (including the optional embedded Multi-Stream TTC Gateway on `ttc-port: 8081` fronting Radiance's internal `backend: 127.0.0.1:8080`):

```yaml
server:
  host: 127.0.0.1
  port: 8080
  kernels: opencast,libr4d,spechub,libavx,libgeneric

plugin-options:
  opencast:
    bundle: /path/to/control-vector.ocast
    profile: quality          # auto | quality | fast | agentic-safe
    ttc-port: 8081            # 0 = disabled; >0 = start embedded Multi-Stream TTC gateway
    ttc-host: 0.0.0.0
    backend: 127.0.0.1:8080

models:
  target:
    model: /path/to/model.rad
    control-vector: on
    control-vector-file: /path/to/control-vector.shim.gguf
```

4. Launch Radiance normally (environment variables `OPENCAST_BUNDLE`, `OPENCAST_PROFILE`, `OPENCAST_TTC_PORT`, `OPENCAST_TTC_HOST`, and `OPENCAST_BACKEND` are also supported and take precedence over `plugin-options:`):

```bash
radiance --config serve.yaml
# Point OpenAI-compatible clients at http://127.0.0.1:8081/v1/chat/completions (TTC enabled)
# Live TTC stats: curl http://127.0.0.1:8081/_opencast/ttc/stats
```

### Alternative: Standalone `ocast-ttc-proxy` Sidecar

If you prefer running the Multi-Stream TTC Gateway as an external sidecar process instead of an embedded thread inside `opencast.so` (keep `ttc-port: 0` in `serve.yaml`):

```bash
./build/ocast-ttc-proxy \
  --bundle /path/to/control-vector.ocast \
  --listen 0.0.0.0:8081 \
  --backend 127.0.0.1:8080
```

## `.ocast` v1 CLI (`python/ocast_cli.py`)

Zero external dependencies (Python 3.10+ stdlib only):

```bash
# Inspect header, flags, SHA-256, embedded policy, and tensor table
python3 python/ocast_cli.py inspect control-vector.ocast

# Machine-readable JSON inspection
python3 python/ocast_cli.py inspect control-vector.ocast --json

# Strict verification (magic, version, 256-B alignment, non-overlapping bounds, finite values, SHA-256)
python3 python/ocast_cli.py verify control-vector.ocast

# Change default profile and re-sign SHA-256 trailer
python3 python/ocast_cli.py set-default-profile control-vector.ocast fast -o control-vector-fast.ocast
```

## `.ocast` v1 Binary Layout

| Section | Offset | Size | Details |
| --- | --- | --- | --- |
| **Header** | `0` | `64 B` | `<8sIIQQQIIQQ`: `OCAST\0\0\0`, `version=1`, `flags`, `policy_offset=64`, `policy_size`, `tensor_table_offset`, `tensor_count`, `reserved=0`, `payload_offset`, `total_payload_bytes` |
| **Policy JSON** | `64` | `policy_size` | Compact UTF-8 JSON (`profiles`, `auto_select`, `cast`, `token_gates`) |
| **Tensor Directory** | `align256(64 + policy_size)` | `M * 64 B` | `<28sBBH4IQQ`: `name[28]`, `dtype`, `ndim`, `pad=0`, `dims[4]`, 256-B aligned absolute `data_offset`, `byte_size` |
| **Payload** | `align256(table_end)` | `total_payload_bytes` | 256-B aligned C-contiguous tensor data |
| **Trailer** | `EOF - 32` | `32 B` | Raw `SHA-256(file[0 : EOF - 32])` |

## License

Apache License 2.0 — see [LICENSE](LICENSE).
