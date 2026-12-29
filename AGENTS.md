# AGENTS.md — Agent & Developer Guide for `RadianceOpenCast` (`v7.0.0`)

This file gives coding agents and engineers the exact architecture, binary roles, invariants, System-1 Proxy contract, and build/test checklist for **RadianceOpenCast v7.0**.

---

## 1. Repository Architecture & Binary Roles

`RadianceOpenCast` builds **three** artifacts from a single CMake tree (all 100% out-of-tree against unmodified Stock Radiance `2.7.0 – 2.13.0+`):

| Artifact | Source | Purpose | Bundle Format |
| :--- | :--- | :--- | :--- |
| **`opencast_tap.so`** *(NEW in v7.0, ROCm/HIP)* | `src/opencast_tap_v4.hip` (protocol mirrors `src/ocrv_protocol.h`) | Radiance ABI-53 kernel-wrapping GPU steering plugin for `wres` + MoE router ops (wraps `libr4d_nemochonk.so` via `OPENCAST_REAL_NEMO_SO`, supporting `nemochonk-nano-95b-v1-next` `hc_streams=3` and compatible `wres` models) without requiring Radiance to schedule `hc_cast_*` ops. | `.ocrv` pack + 32 KB `live_ctrl.bin` |
| **`opencast.so`** | `src/opencast_plugin.cpp`, `src/opencast_hip.hip`, `src/opencast_host.cpp`, `src/ocast_loader.cpp`, `src/exports.cpp` | Official Radiance CAST op-schema kernel plugin (`hc_cast_route`, `hc_cast_add`, `hc_token_gate_*`, `r4d_cast_think_exit_bias`, `v6.5.1` dual-depth early prefill probe). | `.ocast` v1/v2/v3 + GGUF shim |
| **`ocast-ttc-proxy`** | `tools/ocast_ttc_proxy.cpp` + `src/ocast_v7_gateway.cpp` + `src/ocast_ttc_gateway.cpp` | Zero-dependency C++17 drop-in OpenAI HTTP/SSE proxy with **two modes**: (1) **v7.0 System-1 Live Gateway** (`--live-ctrl`) and (2) **Classic Multi-Stream TTC Gateway** (`--bundle`). | `live_ctrl.bin` *(v7)* or `.ocast` *(classic)* |

### Decision Rule: Which stack should an agent choose?
- If the model uses a **Protocol v4 `.ocrv` + `live_ctrl_*.bin` bundle** (e.g., `nemochonk-nano-95b-v1-next`):
  - Build on a ROCm/HIP host (`-DOPENCAST_GPU_TARGETS=gfx1201`), copy `build/opencast_tap.so` to `$RADIANCE_HOME/kernels/`.
  - Load **`opencast_tap.so`** in Radiance (`kernels: "opencast_tap,libr4d_heph,libr4d,..."`), and set **`OPENCAST_REAL_NEMO_SO`** (default `/plugins/kernels/libr4d_nemochonk.so`), **`OPENCAST_ROUTER_PACK`**, and **`OPENCAST_LIVE_CTRL`**.
  - Optional `opencast_tap.so` env vars: `OPENCAST_LIVE_TELEM`, `OPENCAST_PACK_SWAP_PATH`, `OPENCAST_HC_STREAMS`, `OPENCAST_CAP_ALPHA`, `OPENCAST_BRAKE_ALPHA`, `OPENCAST_REP_ALPHA`, `OPENCAST_REP_COS`, `OPENCAST_REP_STREAK`, `OPENCAST_GEN_START`, `OPENCAST_GEN_FULL`, `OPENCAST_OOD_MULT`.
  - Front Radiance with **`ocast-ttc-proxy --live-ctrl <live_ctrl.bin> --listen 127.0.0.1:8200 --backend 127.0.0.1:8098`**.
  - Point OpenAI clients / benchmarks at **`http://127.0.0.1:8200/v1`**.
- If the model uses a **`.ocast` v1/v2/v3 bundle** (e.g., Qwen4, Gemma4, HY4):
  - Load **`opencast.so`** in Radiance with `control-vector-file: *.shim.gguf` and `plugin-options.opencast.bundle: *.ocast`.
  - Optionally enable the embedded TTC gateway (`ttc-port: 8081`) or run `ocast-ttc-proxy --bundle *.ocast`.

---

## 2. How to Operate the v7.0 System-1 Proxy (`ocast-ttc-proxy --live-ctrl`)

The v7.0 System-1 Gateway (`src/ocast_v7_gateway.cpp`) is a **zero-dependency C++17 OpenAI proxy** designed to sit directly in front of Radiance (`http://127.0.0.1:8098`). No Python runtime is required.

### Launch Commands

```bash
# Full v7.0 System-1 mode (GPU per-request IPC + DEER+EAT + Creative Stock-Bypass + s1 + Unlimited Ramps):
./build/ocast-ttc-proxy \
  --live-ctrl /path/to/live_ctrl.bin \
  --model nemochonk-nano-95b-v1-next \
  --listen 127.0.0.1:8200 \
  --backend 127.0.0.1:8098

# Proxy-only mode (DEER+EAT + s1 without writing live_ctrl.bin):
./build/ocast-ttc-proxy --v7-proxy-only --listen 127.0.0.1:8200 --backend 127.0.0.1:8098
```

### CLI Flags (v7.0 System-1 Mode)
- `-c, --live-ctrl <path>`: Path to the **same** 32 KB `live_ctrl.bin` watched by `opencast_tap.so` (or `$OPENCAST_LIVE_CTRL`). Enables atomic per-request `RequestPolicyQueue[16]` handoff.
- `--v7-proxy-only`: Run v7.0 proxy features (`DEER+EAT`, `s1`, SSE keepalives) without touching `live_ctrl.bin`.
- `-m, --model <name>`: Default model ID returned by `GET /v1/models`.
- `--no-deer`: Disable Cost-Aware `DEER+EAT` early-exit probes.
- `--no-s1`: Disable `s1` Budget Forcing on capped requests.
- `--no-creative-bypass`: Disable `Creative Stock-Bypass`.
- `-l, --listen <[host:]port>`: Proxy bind endpoint (default `127.0.0.1:8200` in v7 mode).
- `-u, --backend <[host:]port>`: Upstream Radiance HTTP server (default `127.0.0.1:8098` in v7 mode).

### Endpoints & Live Health Monitoring
- `POST /v1/chat/completions` — Full OpenAI Chat Completions (`stream: true` SSE and `stream: false` JSON, multi-turn `messages`, `tools` / `tool_calls`, multimodal `image_url`, `reasoning_content`, `usage`).
- `GET /v1/models` — Returns OpenAI model list.
- `GET /health` (or `/v1/health`) — Returns live JSON counters:
  ```json
  {"ok":true,"service":"opencast-v7-gateway","requests_total":64,"creative_bypass_total":2,"deer_accepted_total":19,"s1_forced_total":0}
  ```

### Exact Runtime Behavior Agents Must Know
1. **`--no-cap` (Unlimited Generation):** When the client omits `max_tokens` (and `max_completion_tokens`), the proxy omits `max_tokens` upstream (never silently caps to `4096`), scales GPU brake ramps to **`gen_start >= 40000`, `gen_full >= 72000`, `cap_decay 120000..160000`**, disables `s1 Budget Forcing`, and keeps **`DEER+EAT`** + **`Creative Stock-Bypass`** active.
2. **Tight-Budget Requests (`16k..65k`):** Automatically scales GPU brake ramps to `55%..88%` of `max_tokens` and enables **`s1 Budget Forcing`** at `84%` thinking budget (snaps cleanly to a line boundary and issues a KV-prefix-reusing `[/THINK]` continuation so the model finishes its answer instead of dying at `max_tokens`).
3. **Cost-Aware `DEER+EAT` Early Exit:** Streams upstream with `logprobs: true, top_logprobs: 5` (0 ms overhead on Radiance). Past `6,000` thinking tokens on reflection transitions (`\nWait`, `\nAlternatively`, `\nLet me double-check`, `\nHold on`), runs a 384-token KV-prefix-reusing probe and exits early **only if** both `mean_logprob >= -0.18` AND `EAT_shannon_entropy <= 0.12`. Automatically skipped on `tools` requests.
4. **Creative Stock-Bypass:** On creative prose/poetry/acrostic/lipogram prompts (when not coding/math/matrix/loop/refusal), atomically enqueues `master_enable = OFF` (`hint_route = 4`) into `live_ctrl.bin`'s `RequestPolicyQueue[16]` so the GPU runs 100% pure Stock for that sequence without disturbing concurrent requests in the same GPU batch.
5. **15-Second SSE Keepalives & OpenAI-Standard `finish_reason`:** During long unlimited reasoning traces, streaming clients receive `: keepalive\n\n` SSE comments every 15s so HTTP read timeouts never trip. Any internal `loop_guard` termination is mapped to standard OpenAI `finish_reason: "length"`.
6. **File Permissions & Shared IPC Path:** `ocast-ttc-proxy` and Radiance (`opencast_tap.so`) MUST point to the **exact same writable `live_ctrl.bin` path** (on the same filesystem so `rename(tmp, path)` is atomic). Never write directly in-place into `live_ctrl.bin` — always use `save_live_ctrl_atomic()` (`live_ctrl.bin.tmp` → `rename()`).

---

## 3. Critical Engineering Invariants (Do Not Break!)

1. **Protocol v4 POD ABI Sizes (`src/ocrv_protocol.h` & `src/opencast_tap_v4.hip`):**
   - `sizeof(OcrvHeader) == 60`
   - `sizeof(RoutePolicy) == 176`
   - `sizeof(RequestPolicySlot) == 192`
   - `sizeof(PromptLogEntry) == 448`
   - `sizeof(LiveCtrlBlock) == 32768`
   - `sizeof(LiveTelemBlock) == 32768`
   - Any change to these structs MUST preserve exact byte offsets and `static_assert` sizes across `ocrv_protocol.h`, `opencast_tap_v4.hip`, and `opencast/studio/protocol.py`.
2. **Radiance AQL-Graph Invariant (`src/opencast_tap_v4.hip`):**
   - Wrapped HIP kernels MUST launch a **constant kernel count** regardless of live flag flips! Always check live flags **on GPU** via host-mapped `g_dev_ctrl[r]` (never branch kernel launches on the host based on dynamic flags), and resolve MoE layers via constant bias-pointer lookup (`resolve_moe_layer_idx`), never a mutable launch counter.
3. **Uncompressed HIP Fat Binaries:**
   - Keep `--no-offload-compress` on all HIP compile/link targets (`opencast` and `opencast_tap`) — Radiance's AQL code loader requires uncompressed HIP fat binaries.
4. **Backward Compatibility of `opencast.so`:**
   - Keep `rad_plugin_info()->version` synchronized between `src/exports.cpp`, `CMakeLists.txt`, and `tests/ocast_plugin_test.cpp`. Never break `.ocast` v1/v2/v3 loading or `ocast-ttc-proxy --bundle`.

---

## 4. Build, Test & Pre-Commit Checklist

```bash
# Configure (against installed Radiance CMake package OR source tree)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DRADIANCE_SRC_DIR=/path/to/radiance

# Build all targets (opencast.so, opencast_tap.so [when HIP enabled], ocast-ttc-proxy, ocast_plugin_test)
cmake --build build -j

# Run full C++ & Python CLI test suite (MUST be 100% PASS, 0 compiler warnings)
ctest --test-dir build --output-on-failure

# Verify CLI help for both v7 System-1 and classic modes
./build/ocast-ttc-proxy --help
```

Before committing any change:
- [ ] `cmake --build build -j` succeeds with 0 warnings and 0 errors.
- [ ] `ctest --test-dir build --output-on-failure` reports `100% tests passed` (`ocast_plugin_test` + `ocast_cli_test`).
- [ ] Any edit to `src/ocrv_protocol.h` or `src/opencast_tap_v4.hip` passes all `static_assert` size checks and is verified on ROCm HIP (`--offload-arch=gfx1201 --no-offload-compress`).
