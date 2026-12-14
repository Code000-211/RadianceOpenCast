# RadianceOpenCast

Standalone out-of-tree **CAST v4** kernel plugin (`opencast.so`) and `.ocast` v1/v2 CLI for **Stock Radiance 2.7.0+** (ABI 49).

RadianceOpenCast brings full CAST v4 activation steering—**Low-Rank (`r=4`) conditional geodesic steering**, **Multi-Prototype (`K=4`) per-token behavioral gates**, **`.ocast v2` per-stream `rho` / `stream_scale` specialization**, **stream-whitened OOD routing**, and **multi-profile auto-routing**—to unmodified Radiance 2.7.0+ installations as a drop-in kernel plugin.

## Key Features

- **Single-File `.ocast` v1/v2 Binary Format**: Self-contained container with a 64-byte header, embedded UTF-8 Policy JSON, 256-byte aligned tensor payloads (`F32`/`F16`/`BF16`), optional v2 per-stream `exp.rho` / `exp.stream_scale` / `gate.rho` / `gate.stream_scale` tensors and `multi_stream_ttc` policy, and a mandatory 32-byte raw SHA-256 EOF trailer verified before trusting any field.
- **Low-Rank `r=4` Conditional Geodesic Steering (`mode == 4`)**: Per-stream (`hc >= 1`, e.g. Qwen4 `hc=4`) one-sided conditional gate `z_k = max(0, tanh(dot(v_{s,k}, h_s) / ||h_s|| + b_{s,k}))`, scale-invariant clamped step `alpha * stream_scale * ||h_s|| / max(1, ||delta||)`, and exact norm-preserving (or `rho`-scaled) projection to `rho * ||h_s||`.
- **Multi-Prototype `K=4` Per-Token Gates (`stream_mean_cos`)**: Evaluates `score_g = max_k mean_s cos(h_s - mu_s, c_{g,k,s})` across valid Hyper-Connection streams, driving smooth ramp + leaky-PID loop braking without loud-stream dominance.
- **Multi-Profile Auto-Routing**: Ships `quality`, `fast`, and `agentic-safe` (Safety-Only: unthrottled `<think>` + Answer with `think_exit` loop protection) inside one `.ocast` file.
- **Zero-Sync HIP & Host Reference Kernels**: Self-contained HIP (`gfx11`/`gfx12`) and C++ host kernels with zero dependency on private `libr4d/` internals, registered at higher priority (`priority = 200`) than built-in kernels.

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

This produces `build/opencast.so` (and the standalone test binary `build/ocast_plugin_test`).

## Drop-In Usage with Unmodified Stock Radiance 2.7.0+

1. Copy `build/opencast.so` into your Radiance `kernels/` directory (e.g., `$RADIANCE_HOME/kernels/opencast.so`).
2. Generate the lightweight Stock Radiance 2.7.0 GGUF+JSON shim from your `.ocast` bundle (this tells stock Radiance 2.7.0 to schedule the CAST/token-gate ops in the graph while `opencast.so` uploads and runs the full CAST v4 tensors on GPU):

```bash
python3 python/ocast_cli.py emit-shim control-vector.ocast -o control-vector.shim.gguf
```

3. Add `opencast` first in your server YAML `kernels:` list and enable `control-vector` pointing to the shim:

```yaml
server:
  host: 127.0.0.1
  port: 8080
  kernels: opencast,libr4d,spechub,libavx,libgeneric
models:
  target:
    model: /path/to/model.rad
    control-vector: on
    control-vector-file: /path/to/control-vector.shim.gguf
```

4. Point `OPENCAST_BUNDLE` to your `.ocast` file and launch Radiance:

```bash
export OPENCAST_BUNDLE=/path/to/control-vector.ocast
export OPENCAST_PROFILE=quality   # quality | fast | agentic-safe
radiance --config serve.yaml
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

## LoRA-to-Control-Vector Distillation (`python/lora_to_cvec.py`)

Standalone PyTorch + HuggingFace (`torch`, `transformers`, `peft`, `numpy`) trainer that distills any PEFT LoRA adapter into `.ocast` v1 bundles and/or Stock Radiance 2.7.0+ `.gguf` + `.json` sidecars (supporting both `hc=1` and Hyper-Connection `hc>1` models):

```bash
# Run CPU-only synthetic self-test (no model download or GPU required)
python3 python/lora_to_cvec.py --dry-run-synthetic

# Distill a PEFT LoRA adapter via mean_diff, inc_diff, and Top-K forward KL (topk_kd)
python3 python/lora_to_cvec.py \
  --model-dir /path/to/base-hf-model \
  --adapter-dir /path/to/peft-lora \
  --calib-jsonl /path/to/calib.jsonl \
  --layers 15-35 --hc 4 --arch-hint qwen4exp \
  --methods mean_diff,inc_diff,topk_kd \
  --export-format both --out-dir ./distilled_cvec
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
