#!/usr/bin/env python3
"""lora_to_cvec.py -- Standalone LoRA-to-Control-Vector Distillation Trainer.

Distills any HuggingFace PEFT LoRA adapter into Radiance-compatible control vectors
(`.ocast` v1 single-file bundles and/or Stock Radiance 2.7.0+ `.gguf` + `.json` sidecars)
using pure PyTorch + HuggingFace (`torch`, `transformers`, `peft`, `numpy`) with zero
inference-engine runtime dependencies.

Implements three apples-to-apples extraction / distillation methods on identical calibration
trajectories (supporting both standard `hc=1` transformers and Hyper-Connection `hc>1` models):

  1. `mean_diff` (Direct Mean Activation Diff + Rank-1/Rank-2 SVD Diagnostic):
     `v_l = mean_t(h_l^{LoRA}(t) - h_l^{base}(t))` across all `hc` residual streams,
     retaining 100% of mean-shift energy without scalar projection collapse.

  2. `inc_diff` (Layer-Local Incremental Diff):
     `v_l = mean_t(Delta h_l(t) - Delta h_{l-1}(t))`, eliminating multi-layer cascade
     double-counting across adjacent decoder blocks.

  3. `topk_kd` (Top-K Soft-Target Teacher-Student Forward KL Distillation):
     Caches the LoRA teacher's exact Top-K (`K=64` default) token IDs, log-probabilities,
     and residual tail probability `p_tail = 1 - sum_{k<=K} p_T(w_k)` over the response
     steering window `[resp_start, steer_hi)`, then optimizes RMS-normalized per-layer,
     per-stream steering vectors `v_l in R^{hc x n}` via exact chunked truncated-support
     forward KL:

       L_KD(t) = sum_{k=1}^K p_k (log p_k - log q_v(w_k))
               + p_tail (log p_tail - log(1 - sum_{k=1}^K q_v(w_k)))

     Prompt positions `[0, resp_start)` are never mutated during forward passes.

CPU-only synthetic self-test (no model download or GPU required):
  python3 python/lora_to_cvec.py --dry-run-synthetic
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Layer Range & Calibration Data Helpers
# ---------------------------------------------------------------------------


def parse_layers(spec: str) -> list[int]:
    """Parse layer spec like '15-35' or '12,14-18,24' into sorted unique ints."""
    out: set[int] = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid layer range '{tok}': end < start")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(tok))
    if not out:
        raise ValueError(f"Empty layer specification: {spec!r}")
    return sorted(out)


@dataclass
class CalibItem:
    ids: torch.Tensor  # [1, T] int64
    resp_start: int
    action_pos: int | None = None


def load_calib_jsonl(
    path: Path,
    tokenizer: Any,
    *,
    max_length: int = 4096,
    max_resp_tokens: int = 1024,
    max_records: int = 300,
) -> list[CalibItem]:
    """Load calibration examples from JSONL.

    Supported row schemas:
      - {"prompt": "...", "response": "..."}
      - {"messages": [{"role": "user", ...}, ..., {"role": "assistant", "content": "..."}]}
    """
    items: list[CalibItem] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if len(items) >= max_records:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 2:
                msgs = row["messages"]
                if msgs[-1].get("role") != "assistant":
                    continue
                prompt_msgs = msgs[:-1]
                if hasattr(tokenizer, "apply_chat_template"):
                    prompt_ids = tokenizer.apply_chat_template(
                        prompt_msgs, tokenize=True, add_generation_prompt=True
                    )
                    full_ids = tokenizer.apply_chat_template(
                        msgs, tokenize=True, add_generation_prompt=False
                    )
                    if not isinstance(prompt_ids, list):
                        prompt_ids = list(prompt_ids)
                    if not isinstance(full_ids, list):
                        full_ids = list(full_ids)
                else:
                    prompt_txt = "\n".join(str(m.get("content", "")) for m in prompt_msgs) + "\n"
                    resp_txt = str(msgs[-1].get("content", ""))
                    prompt_ids = tokenizer.encode(prompt_txt, add_special_tokens=True)
                    full_ids = prompt_ids + tokenizer.encode(resp_txt, add_special_tokens=False)
            elif "prompt" in row and "response" in row:
                prompt_ids = tokenizer.encode(str(row["prompt"]), add_special_tokens=True)
                resp_ids = tokenizer.encode(str(row["response"]), add_special_tokens=False)
                full_ids = list(prompt_ids) + list(resp_ids)
            else:
                continue

            resp_start = len(prompt_ids)
            if len(full_ids) <= resp_start + 1:
                continue
            max_end = min(len(full_ids), resp_start + max_resp_tokens, max_length)
            if max_end <= resp_start + 1:
                continue
            clipped = full_ids[:max_end]
            action_pos = row.get("action_pos")
            if isinstance(action_pos, int) and not (resp_start <= action_pos < max_end):
                action_pos = None
            items.append(
                CalibItem(
                    ids=torch.tensor([clipped], dtype=torch.long),
                    resp_start=resp_start,
                    action_pos=action_pos if isinstance(action_pos, int) else None,
                )
            )
    if not items:
        raise ValueError(f"No valid calibration trajectories loaded from {path}")
    return items


def find_decoder_layers(model: nn.Module, layers_attr: str | None = None) -> list[nn.Module]:
    """Locate the transformer decoder block list on a HuggingFace CausalLM."""
    if layers_attr:
        cur: Any = model
        for part in layers_attr.split("."):
            cur = getattr(cur, part)
        return list(cur)
    candidates = (
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("model", "decoder", "layers"),
        ("layers",),
    )
    for path in candidates:
        cur = model
        ok = True
        for part in path:
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            return list(cur)
    raise ValueError(
        "Could not auto-detect decoder layers; pass --layers-attr (e.g. 'model.layers')."
    )


# ---------------------------------------------------------------------------
# Exact Top-K + Residual Tail Teacher Distribution & Chunked Forward KL
# ---------------------------------------------------------------------------


@dataclass
class TopKTeacherEntry:
    """Compact teacher distribution for one steered trajectory."""

    ids: torch.Tensor  # [1, T] int64
    resp_start: int
    steer_lo: int  # == resp_start (never steers prompt positions < resp_start)
    steer_hi: int  # exclusive token index end
    topk_ids: torch.Tensor  # [L_act, K] int32
    topk_logp: torch.Tensor  # [L_act, K] float16
    tail_prob: torch.Tensor  # [L_act] float16
    token_weights: torch.Tensor  # [L_act] float32


def extract_topk_teacher_distribution(
    logits: torch.Tensor,
    *,
    steer_lo: int,
    steer_hi: int,
    topk: int = 64,
    action_pos: int | None = None,
    action_boundary_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact Top-K log-probabilities and residual tail mass over `[steer_lo, steer_hi)`."""
    T = int(logits.shape[1])
    hi = min(int(steer_hi), T - 1)
    lo = min(int(steer_lo), hi)
    if hi <= lo:
        raise ValueError(f"Empty steering window [{lo}, {hi}) for T={T}")
    sub = logits[0, lo:hi, :].float()  # [L_act, V]
    log_z = torch.logsumexp(sub, dim=-1, keepdim=True)
    log_p_full = sub - log_z
    k_eff = min(int(topk), int(sub.shape[-1]))
    top_lp, top_idx = torch.topk(log_p_full, k=k_eff, dim=-1)
    top_p_sum = top_lp.exp().sum(dim=-1).clamp(min=0.0, max=1.0 - 1e-7)
    tail_p = (1.0 - top_p_sum).clamp(min=1e-7, max=1.0)

    L_act = hi - lo
    weights = torch.ones((L_act,), dtype=torch.float32)
    if action_boundary_weight != 1.0 and action_pos is not None:
        for rel_i in range(L_act):
            abs_pos = lo + rel_i
            if (action_pos - 4) <= abs_pos < (action_pos + 12):
                weights[rel_i] = float(action_boundary_weight)

    return (
        top_idx.to(torch.int32).cpu(),
        top_lp.to(torch.float16).cpu(),
        tail_p.to(torch.float16).cpu(),
        weights.cpu(),
    )


def truncated_topk_forward_kl(
    student_logits: torch.Tensor,  # [L_act, V]
    topk_ids: torch.Tensor,  # [L_act, K]
    topk_logp: torch.Tensor,  # [L_act, K]
    tail_prob: torch.Tensor,  # [L_act]
    token_weights: torch.Tensor | None = None,  # [L_act]
    chunk_size: int = 512,
) -> torch.Tensor:
    """Exact chunked Top-K + residual-tail Forward KL `KL(p_T || q_v)` with O(chunk * V) memory."""
    L_act = int(student_logits.shape[0])
    dev = student_logits.device
    w_all = (
        token_weights.to(device=dev, dtype=torch.float32)
        if token_weights is not None
        else torch.ones((L_act,), device=dev, dtype=torch.float32)
    )
    total_loss = torch.zeros((), device=dev, dtype=torch.float32)
    total_w = torch.zeros((), device=dev, dtype=torch.float32)

    for s in range(0, L_act, chunk_size):
        e = min(L_act, s + chunk_size)
        z = student_logits[s:e].float()
        log_z = torch.logsumexp(z, dim=-1, keepdim=True)
        idx = topk_ids[s:e].to(device=dev, dtype=torch.long)
        q_logp_k = z.gather(dim=-1, index=idx) - log_z
        p_logp_k = topk_logp[s:e].to(device=dev, dtype=torch.float32)
        p_k = p_logp_k.exp()

        kl_top = (p_k * (p_logp_k - q_logp_k)).sum(dim=-1)

        p_tail = tail_prob[s:e].to(device=dev, dtype=torch.float32).clamp(min=1e-7, max=1.0)
        q_top_sum = q_logp_k.exp().sum(dim=-1).clamp(min=0.0, max=1.0 - 1e-7)
        q_tail = (1.0 - q_top_sum).clamp(min=1e-7, max=1.0)
        kl_tail = p_tail * (p_tail.log() - q_tail.log())

        kl_tok = (kl_top + kl_tail).clamp(min=0.0)
        wc = w_all[s:e]
        total_loss = total_loss + (kl_tok * wc).sum()
        total_w = total_w + wc.sum()

    return total_loss / total_w.clamp(min=1e-8)


# ---------------------------------------------------------------------------
# Methods `mean_diff` & `inc_diff`
# ---------------------------------------------------------------------------


def compute_mean_and_incremental_diffs(
    h_ft_by_layer: Mapping[int, Sequence[torch.Tensor]],
    h_base_by_layer: Mapping[int, Sequence[torch.Tensor]],
    target_layers: Sequence[int],
    *,
    hc_streams: int,
    n_embd: int,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, dict[str, float]]]:
    """Compute exact `mean_diff` (`mean(Delta h)`) and `inc_diff` (`mean(Delta h_l - Delta h_{l-1})`)."""
    mean_vecs: dict[int, np.ndarray] = {}
    inc_vecs: dict[int, np.ndarray] = {}
    diag: dict[int, dict[str, float]] = {}

    for l in target_layers:
        d_list = [
            (ft.float().reshape(-1, hc_streams * n_embd) - ba.float().reshape(-1, hc_streams * n_embd))
            for ft, ba in zip(h_ft_by_layer[l], h_base_by_layer[l])
        ]
        D_mat = torch.cat(d_list, dim=0)
        H_base_mat = torch.cat(
            [ba.float().reshape(-1, hc_streams * n_embd) for ba in h_base_by_layer[l]], dim=0
        )

        mean_d = D_mat.mean(dim=0)
        h_norm = float(H_base_mat.norm(dim=-1).mean().item())
        d_norm = float(mean_d.norm().item())
        rel_pct = 100.0 * d_norm / max(h_norm, 1e-8)

        centered = D_mat - mean_d.unsqueeze(0)
        sv = torch.linalg.svdvals(centered) if centered.shape[0] >= 2 else torch.zeros(2)
        tot_e = float((sv**2).sum().item()) + 1e-12
        r1_e = float((sv[0] ** 2).item() / tot_e) if sv.numel() >= 1 else 0.0
        r2_e = float(((sv[:2] ** 2).sum().item()) / tot_e) if sv.numel() >= 2 else r1_e

        mean_vecs[l] = mean_d.reshape(hc_streams, n_embd).cpu().numpy().astype(np.float32)

        if (l - 1) in h_ft_by_layer and (l - 1) in h_base_by_layer:
            inc_list = [
                (
                    ft_l.float().reshape(-1, hc_streams * n_embd)
                    - ba_l.float().reshape(-1, hc_streams * n_embd)
                )
                - (
                    ft_p.float().reshape(-1, hc_streams * n_embd)
                    - ba_p.float().reshape(-1, hc_streams * n_embd)
                )
                for ft_l, ba_l, ft_p, ba_p in zip(
                    h_ft_by_layer[l],
                    h_base_by_layer[l],
                    h_ft_by_layer[l - 1],
                    h_base_by_layer[l - 1],
                )
            ]
            mean_inc = torch.cat(inc_list, dim=0).mean(dim=0)
        else:
            mean_inc = mean_d
        inc_norm = float(mean_inc.norm().item())
        inc_vecs[l] = mean_inc.reshape(hc_streams, n_embd).cpu().numpy().astype(np.float32)

        diag[l] = {
            "base_h_norm": round(h_norm, 4),
            "mean_diff_norm": round(d_norm, 6),
            "mean_diff_pct_of_h": round(rel_pct, 4),
            "inc_diff_norm": round(inc_norm, 6),
            "inc_diff_pct_of_h": round(100.0 * inc_norm / max(h_norm, 1e-8), 4),
            "r1_energy": round(r1_e, 5),
            "r2_energy": round(r2_e, 5),
        }

    return mean_vecs, inc_vecs, diag


# ---------------------------------------------------------------------------
# Method `topk_kd` (RMS-Normalized Soft-Target Forward KL Distillation)
# ---------------------------------------------------------------------------


class SteerableStreamVectors(nn.Module):
    """RMS-normalized per-layer, per-stream additive control vectors for `hc >= 1`."""

    def __init__(
        self,
        layers: Sequence[int],
        hc_streams: int,
        n_embd: int,
        stream_rms: Mapping[int, torch.Tensor],
        rms_cap_ratio: float = 0.15,
        warm_start_vecs: Mapping[int, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.layers = tuple(int(l) for l in layers)
        self.hc_streams = int(hc_streams)
        self.n_embd = int(n_embd)
        self.rms_cap_ratio = float(rms_cap_ratio)
        self.stream_rms = {int(l): stream_rms[int(l)].float() for l in self.layers}
        self.u_params = nn.ParameterDict()
        for l in self.layers:
            init = torch.zeros((self.hc_streams, self.n_embd), dtype=torch.float32)
            if warm_start_vecs is not None and l in warm_start_vecs:
                v0 = torch.from_numpy(warm_start_vecs[l]).float().reshape(self.hc_streams, self.n_embd)
                denom = self.stream_rms[l].clamp(min=1e-4).reshape(self.hc_streams, 1)
                init = (v0 / denom).clamp(-self.rms_cap_ratio, self.rms_cap_ratio)
            self.u_params[str(l)] = nn.Parameter(init)

    def physical_vector(self, layer_idx: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        u = self.u_params[str(layer_idx)]
        rms = self.stream_rms[layer_idx].to(device=device, dtype=torch.float32).reshape(self.hc_streams, 1)
        v = u * rms
        if self.rms_cap_ratio > 0.0:
            v_norm = v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            cap = self.rms_cap_ratio * rms
            scale = torch.clamp(cap / v_norm, max=1.0)
            v = v * scale
        return v.to(dtype=dtype)

    def export_numpy(self) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        with torch.no_grad():
            for l in self.layers:
                v = self.physical_vector(l, device=self.u_params[str(l)].device, dtype=torch.float32)
                out[l] = v.detach().cpu().numpy().astype(np.float32)
        return out


def train_topk_soft_target_kd(
    run_model: nn.Module,
    decoder_layers: Sequence[nn.Module],
    teacher_entries: Sequence[TopKTeacherEntry],
    target_layers: Sequence[int],
    stream_rms: Mapping[int, torch.Tensor],
    *,
    hc_streams: int,
    n_embd: int,
    epochs: int = 4,
    lr: float = 3e-3,
    rms_cap_ratio: float = 0.15,
    grad_accum: int = 4,
    chunk_size: int = 512,
    device: torch.device = torch.device("cpu"),
    warm_start_vecs: Mapping[int, np.ndarray] | None = None,
    seed: int = 42,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Optimize `min_v KL(p_teacher || p_{base+v})` strictly over `[steer_lo, steer_hi)`."""
    t0 = time.time()
    torch.manual_seed(seed)
    random.seed(seed)

    vecs = SteerableStreamVectors(
        layers=target_layers,
        hc_streams=hc_streams,
        n_embd=n_embd,
        stream_rms=stream_rms,
        rms_cap_ratio=rms_cap_ratio,
        warm_start_vecs=warm_start_vecs,
    ).to(device)

    active_span: list[tuple[int, int]] = [(0, 0)]
    handles: list[Any] = []

    def _make_hook(layer_idx: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            lo, hi = active_span[0]
            if hi <= lo:
                return out
            v_flat = vecs.physical_vector(layer_idx, device=h.device, dtype=h.dtype)
            if h.ndim == 4 and h.shape[-2] == hc_streams and h.shape[-1] == n_embd:
                v_add = v_flat.reshape(1, 1, hc_streams, n_embd)
            else:
                v_add = v_flat.reshape(1, 1, hc_streams * n_embd)
            h_new = h.clone()
            h_new[:, lo:hi] = h_new[:, lo:hi] + v_add
            if isinstance(out, tuple):
                return (h_new,) + out[1:]
            return h_new

        return _hook

    for l in target_layers:
        handles.append(decoder_layers[l].register_forward_hook(_make_hook(l)))

    def _forward_entry_kl(idx: int) -> torch.Tensor:
        ent = teacher_entries[idx]
        active_span[0] = (ent.steer_lo, ent.steer_hi)
        out = run_model(input_ids=ent.ids.to(device))
        logits = out.logits if hasattr(out, "logits") else out
        L_act = int(ent.topk_ids.shape[0])
        stu_logits = logits[0, ent.steer_lo : ent.steer_lo + L_act, :]
        return truncated_topk_forward_kl(
            stu_logits,
            ent.topk_ids,
            ent.topk_logp,
            ent.tail_prob,
            ent.token_weights,
            chunk_size=chunk_size,
        )

    try:
        with torch.no_grad():
            init_kls = [float(_forward_entry_kl(i).item()) for i in range(len(teacher_entries))]
        init_kd_kl = sum(init_kls) / max(1, len(init_kls))

        opt = torch.optim.AdamW(vecs.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
        rng = random.Random(seed)
        history: list[dict[str, float]] = []
        n_steps = 0

        for ep in range(epochs):
            order = list(range(len(teacher_entries)))
            rng.shuffle(order)
            opt.zero_grad(set_to_none=True)
            ep_kl = 0.0
            acc = 0
            for pos_i, idx in enumerate(order):
                kl = _forward_entry_kl(idx)
                (kl / float(max(1, grad_accum))).backward()
                ep_kl += float(kl.item())
                acc += 1
                if acc == grad_accum or pos_i == len(order) - 1:
                    torch.nn.utils.clip_grad_norm_(vecs.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    n_steps += 1
                    acc = 0
            history.append({"epoch": float(ep + 1), "mean_kd_kl": round(ep_kl / max(1, len(order)), 6)})

        with torch.no_grad():
            final_kls = [float(_forward_entry_kl(i).item()) for i in range(len(teacher_entries))]
        final_kd_kl = sum(final_kls) / max(1, len(final_kls))
        exported = vecs.export_numpy()
    finally:
        for h in handles:
            h.remove()

    kl_reduction_pct = 100.0 * (init_kd_kl - final_kd_kl) / max(init_kd_kl, 1e-8)
    return exported, {
        "status": "OK",
        "steps": n_steps,
        "n_entries": len(teacher_entries),
        "init_kd_kl": round(init_kd_kl, 6),
        "final_kd_kl": round(final_kd_kl, 6),
        "kl_reduction_pct": round(kl_reduction_pct, 2),
        "history": history,
        "elapsed_sec": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Standards-Compliant Exporters: `.ocast` v1 & Stock Radiance 2.7.0 `.gguf`+`.json`
# ---------------------------------------------------------------------------

OCAST_MAGIC = b"OCAST\x00\x00\x00"
OCAST_HEADER_FMT = "<8sIIQQQIIQQ"
OCAST_TENSOR_FMT = "<28sBBH4IQQ"
OCAST_ALIGN = 256


def _align(x: int, a: int) -> int:
    return (int(x) + a - 1) & ~(a - 1)


def _encode_ocast_tensor(arr: np.ndarray, dtype_str: str) -> tuple[int, bytes]:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(f32)):
        raise ValueError("Refusing to export non-finite control vector values")
    if dtype_str == "f32":
        return 0, f32.tobytes()
    if dtype_str == "f16":
        f16 = f32.astype(np.float16)
        if not np.all(np.isfinite(f16)):
            raise ValueError("Overflow converting control vector to F16")
        return 1, f16.tobytes()
    if dtype_str == "bf16":
        u32 = f32.view(np.uint32)
        # Round-to-nearest-even F32 -> BF16
        lsb = (u32 >> np.uint32(16)) & np.uint32(1)
        rounded = (u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
        return 2, rounded.astype(np.uint16).tobytes()
    raise ValueError(f"Unsupported ocast dtype: {dtype_str!r} (expected f32, f16, or bf16)")


def write_ocast_v1_bundle(
    vectors_by_layer: Mapping[int, np.ndarray],
    out_path: Path,
    *,
    hc_streams: int,
    n_embd: int,
    arch_hint: str = "llama",
    scale: float = 1.0,
    dtype: str = "f32",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a self-contained `.ocast` v1 single-file bundle with 256-B alignment & SHA-256."""
    layers = sorted(int(l) for l in vectors_by_layer.keys())
    if not layers:
        raise ValueError("vectors_by_layer is empty")

    policy: dict[str, Any] = {
        "mode": "add",
        "arch_hint": str(arch_hint),
        "hc": int(hc_streams),
        "scale": float(scale),
        "layer_range": [layers[0], layers[-1]],
    }
    if metadata:
        policy["metadata"] = dict(metadata)

    policy_bytes = json.dumps(
        policy, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")

    tensor_items: list[tuple[str, int, tuple[int, ...], bytes]] = []
    for l in layers:
        arr = np.asarray(vectors_by_layer[l], dtype=np.float32).reshape(hc_streams, n_embd)
        dt_code, raw = _encode_ocast_tensor(arr, dtype)
        dims = (hc_streams, n_embd) if hc_streams > 1 else (n_embd,)
        tensor_items.append((f"direction.{l}", dt_code, dims, raw))

    policy_offset = 64
    policy_size = len(policy_bytes)
    tensor_table_offset = _align(policy_offset + policy_size, OCAST_ALIGN)
    M = len(tensor_items)
    payload_offset = _align(tensor_table_offset + M * 64, OCAST_ALIGN)

    dir_bytes = bytearray()
    payload_chunks: list[bytes] = []
    cur_rel = 0
    for name, dt_code, dims, raw in tensor_items:
        name_b = name.encode("ascii")
        if len(name_b) > 27:
            raise ValueError(f"Tensor name exceeds 27-byte .ocast limit: {name!r}")
        dims4 = list(dims) + [0] * (4 - len(dims))
        dir_bytes += struct.pack(
            OCAST_TENSOR_FMT,
            name_b.ljust(28, b"\x00"),
            dt_code,
            len(dims),
            0,
            dims4[0],
            dims4[1],
            dims4[2],
            dims4[3],
            payload_offset + cur_rel,
            len(raw),
        )
        padded = _align(len(raw), OCAST_ALIGN)
        payload_chunks.append(raw)
        if padded > len(raw):
            payload_chunks.append(b"\x00" * (padded - len(raw)))
        cur_rel += padded

    header = struct.pack(
        OCAST_HEADER_FMT,
        OCAST_MAGIC,
        1,  # version = 1
        0,  # flags = 0 (additive standalone vector)
        policy_offset,
        policy_size,
        tensor_table_offset,
        M,
        0,
        payload_offset,
        cur_rel,
    )

    body = bytearray()
    body += header
    body += policy_bytes
    body += b"\x00" * (tensor_table_offset - len(body))
    body += dir_bytes
    body += b"\x00" * (payload_offset - len(body))
    for chunk in payload_chunks:
        body += chunk

    digest = hashlib.sha256(body).digest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(body)
        fh.write(digest)

    return {
        "ocast_path": str(out_path),
        "ocast_bytes": len(body) + len(digest),
        "n_tensors": M,
        "dtype": dtype,
        "sha256": digest.hex(),
    }


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf_sidecar(
    vectors_by_layer: Mapping[int, np.ndarray],
    out_gguf: Path,
    *,
    hc_streams: int,
    n_embd: int,
    arch_hint: str = "llama",
    scale: float = 1.0,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a Stock Radiance 2.7.0+ compatible GGUF v3 control vector + matching `.json` sidecar."""
    layers = sorted(int(l) for l in vectors_by_layer.keys())
    if not layers:
        raise ValueError("vectors_by_layer is empty")

    per_stream_val = 1 if hc_streams > 1 else 0
    tensors: list[tuple[str, tuple[int, ...], bytes]] = []
    for l in layers:
        arr = np.ascontiguousarray(
            np.asarray(vectors_by_layer[l], dtype=np.float32).reshape(hc_streams, n_embd)
        )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in layer {l} direction tensor")
        ne_dims = (n_embd, hc_streams) if hc_streams > 1 else (n_embd,)
        tensors.append((f"direction.{l}", ne_dims, arr.tobytes()))

    str_kvs = [
        ("general.architecture", "controlvector"),
        ("controlvector.model_hint", str(arch_hint)),
    ]
    u32_kvs = [
        ("controlvector.per_stream", per_stream_val),
    ]

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(str_kvs) + len(u32_kvs))
    for k, v in str_kvs:
        buf += _gguf_str(k) + struct.pack("<I", 8) + _gguf_str(v)
    for k, v in u32_kvs:
        buf += _gguf_str(k) + struct.pack("<II", 4, int(v))

    rel_off = 0
    for name, ne_dims, payload in tensors:
        buf += _gguf_str(name)
        buf += struct.pack("<I", len(ne_dims))
        for d in ne_dims:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", 0, rel_off)  # GGML_TYPE_F32
        rel_off = _align(rel_off + len(payload), 32)

    buf += b"\x00" * (_align(len(buf), 32) - len(buf))
    for _, _, payload in tensors:
        buf += payload
        pad = _align(len(payload), 32) - len(payload)
        if pad:
            buf += b"\x00" * pad

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    out_gguf.write_bytes(buf)

    out_json = out_gguf.with_suffix(".json")
    sidecar: dict[str, Any] = {
        "mode": "add",
        "arch_hint": str(arch_hint),
        "hc": int(hc_streams),
        "per_stream": per_stream_val,
        "scale": float(scale),
        "layer_range": [layers[0], layers[-1]],
    }
    if metadata:
        sidecar["metadata"] = dict(metadata)
    out_json.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")

    return {
        "gguf_path": str(out_gguf),
        "json_path": str(out_json),
        "gguf_bytes": len(buf),
        "n_tensors": len(tensors),
    }


def export_vectors(
    vectors_by_layer: Mapping[int, np.ndarray],
    out_dir: Path,
    stem: str,
    *,
    export_format: str,
    hc_streams: int,
    n_embd: int,
    arch_hint: str,
    scale: float,
    ocast_dtype: str,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {}
    if export_format in ("both", "ocast"):
        info["ocast"] = write_ocast_v1_bundle(
            vectors_by_layer,
            out_dir / f"{stem}.ocast",
            hc_streams=hc_streams,
            n_embd=n_embd,
            arch_hint=arch_hint,
            scale=scale,
            dtype=ocast_dtype,
            metadata=metadata,
        )
    if export_format in ("both", "gguf"):
        info["gguf"] = write_gguf_sidecar(
            vectors_by_layer,
            out_dir / f"{stem}.gguf",
            hc_streams=hc_streams,
            n_embd=n_embd,
            arch_hint=arch_hint,
            scale=scale,
            metadata=metadata,
        )
    return info


# ---------------------------------------------------------------------------
# CPU-Only Synthetic Self-Test (`--dry-run-synthetic`)
# ---------------------------------------------------------------------------


class _SyntheticResidualLM(nn.Module):
    def __init__(self, vocab: int = 128, hc: int = 4, d: int = 16, n_layers: int = 6) -> None:
        super().__init__()
        self.hc = hc
        self.d = d
        self.embed = nn.Embedding(vocab, hc * d)
        self.layers = nn.ModuleList([nn.Linear(hc * d, hc * d, bias=False) for _ in range(n_layers)])
        self.lm_head = nn.Linear(hc * d, vocab, bias=False)
        for layer in self.layers:
            nn.init.eye_(layer.weight)
            layer.weight.data.mul_(0.95)
            layer.weight.data.add_(torch.randn_like(layer.weight) * 0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        teacher_shift: Mapping[int, torch.Tensor] | None = None,
        steer_lo: int = 0,
        steer_hi: int = 0,
        capture_layers: Sequence[int] | None = None,
    ) -> tuple[Any, dict[int, torch.Tensor]]:
        h = self.embed(input_ids)
        caps: dict[int, torch.Tensor] = {}
        cap_set = set(capture_layers or [])
        for li, layer in enumerate(self.layers):
            h = layer(h)
            if teacher_shift is not None and li in teacher_shift and steer_hi > steer_lo:
                h = h.clone()
                h[:, steer_lo:steer_hi, :] = h[:, steer_lo:steer_hi, :] + teacher_shift[li]
            if li in cap_set:
                caps[li] = h.detach()
        logits = self.lm_head(h)
        return type("Out", (), {"logits": logits})(), caps


def _run_one_synthetic_case(*, hc: int, d: int, ocast_dtype: str) -> dict[str, Any]:
    torch.manual_seed(42 + hc)
    n_layers = 6
    target_layers = [2, 3, 4, 5]
    model = _SyntheticResidualLM(vocab=128, hc=hc, d=d, n_layers=n_layers)
    for p in model.parameters():
        p.requires_grad = False

    gt_shift = {l: torch.randn(1, 1, hc * d) * 0.35 for l in target_layers}

    h_ft_by_l: dict[int, list[torch.Tensor]] = {l: [] for l in range(1, n_layers)}
    h_base_by_l: dict[int, list[torch.Tensor]] = {l: [] for l in range(1, n_layers)}
    teacher_entries: list[TopKTeacherEntry] = []

    with torch.no_grad():
        for _ in range(8):
            ids = torch.randint(4, 120, (1, 20), dtype=torch.long)
            resp_start = 10
            steer_lo, steer_hi = resp_start, 19
            out_ft, cap_ft = model(
                ids,
                teacher_shift=gt_shift,
                steer_lo=steer_lo,
                steer_hi=steer_hi,
                capture_layers=range(1, n_layers),
            )
            _out_ba, cap_ba = model(ids, teacher_shift=None, capture_layers=range(1, n_layers))
            for l in range(1, n_layers):
                h_ft_by_l[l].append(cap_ft[l][0, steer_lo:steer_hi, :])
                h_base_by_l[l].append(cap_ba[l][0, steer_lo:steer_hi, :])
            tk_ids, tk_lp, tail_p, tw = extract_topk_teacher_distribution(
                out_ft.logits,
                steer_lo=steer_lo,
                steer_hi=steer_hi,
                topk=64,
                action_pos=15,
                action_boundary_weight=2.0,
            )
            teacher_entries.append(
                TopKTeacherEntry(
                    ids=ids,
                    resp_start=resp_start,
                    steer_lo=steer_lo,
                    steer_hi=steer_hi,
                    topk_ids=tk_ids,
                    topk_logp=tk_lp,
                    tail_prob=tail_p,
                    token_weights=tw,
                )
            )

    mean_vecs, inc_vecs, ab_diag = compute_mean_and_incremental_diffs(
        h_ft_by_l, h_base_by_l, target_layers, hc_streams=hc, n_embd=d
    )
    assert all(mean_vecs[l].shape == (hc, d) for l in target_layers)
    assert all(inc_vecs[l].shape == (hc, d) for l in target_layers)
    cos_inc = [
        float(
            F.cosine_similarity(
                torch.from_numpy(inc_vecs[l]).reshape(1, -1),
                gt_shift[l].reshape(1, -1),
            ).item()
        )
        for l in target_layers
    ]
    assert min(cos_inc) > 0.90, f"Expected inc_diff to recover local shift, got {cos_inc}"

    stream_rms = {
        l: torch.cat(h_base_by_l[l], dim=0).reshape(-1, hc, d).norm(dim=-1).mean(dim=0)
        for l in target_layers
    }

    class _Wrap(nn.Module):
        def __init__(self, m: _SyntheticResidualLM) -> None:
            super().__init__()
            self.m = m

        def forward(self, input_ids: torch.Tensor) -> Any:
            out, _ = self.m(input_ids)
            return out

    wrap = _Wrap(model)
    kd_vecs, kd_metrics = train_topk_soft_target_kd(
        wrap,
        list(model.layers),
        teacher_entries,
        target_layers,
        stream_rms,
        hc_streams=hc,
        n_embd=d,
        epochs=12,
        lr=4e-2,
        rms_cap_ratio=0.50,
        grad_accum=2,
        device=torch.device("cpu"),
        warm_start_vecs=None,
        seed=42,
    )
    assert kd_metrics["kl_reduction_pct"] > 70.0, f"Expected >70% KD KL reduction, got {kd_metrics}"

    # Verify strict 0.0 prompt drift on positions [0, resp_start)
    sample_ids = teacher_entries[0].ids
    with torch.no_grad():
        base_logits = wrap(sample_ids).logits
        steered_out, _ = model(
            sample_ids,
            teacher_shift={l: torch.from_numpy(kd_vecs[l]).reshape(1, 1, hc * d) for l in target_layers},
            steer_lo=teacher_entries[0].steer_lo,
            steer_hi=teacher_entries[0].steer_hi,
        )
        prompt_max_diff = float(
            (base_logits[0, : teacher_entries[0].resp_start] - steered_out.logits[0, : teacher_entries[0].resp_start])
            .abs()
            .max()
            .item()
        )
    assert prompt_max_diff == 0.0, f"Expected 0.0 prompt drift, got {prompt_max_diff}"

    # Verify both .ocast v1 (via ocast_cli.parse_ocast_file) and .gguf+.json exports
    this_dir = Path(__file__).resolve().parent
    if str(this_dir) not in sys.path:
        sys.path.insert(0, str(this_dir))
    import ocast_cli  # type: ignore

    export_checks: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix=f"lora_cvec_hc{hc}_") as td:
        td_p = Path(td)
        for name, vecs in (("mean_diff", mean_vecs), ("inc_diff", inc_vecs), ("topk_kd", kd_vecs)):
            art = export_vectors(
                vecs,
                td_p / name,
                f"synth_{name}_hc{hc}",
                export_format="both",
                hc_streams=hc,
                n_embd=d,
                arch_hint="qwen4exp" if hc > 1 else "llama",
                scale=1.0,
                ocast_dtype=ocast_dtype,
                metadata={"method": name, "hc": hc},
            )
            parsed = ocast_cli.parse_ocast_file(art["ocast"]["ocast_path"], check_finite=True)
            assert parsed.sha256_ok and not parsed.errors, f"ocast verify failed: {parsed.errors}"
            assert parsed.tensor_count == len(target_layers)
            gguf_raw = Path(art["gguf"]["gguf_path"]).read_bytes()
            assert gguf_raw[:4] == b"GGUF"
            sidecar = json.loads(Path(art["gguf"]["json_path"]).read_text(encoding="utf-8"))
            assert sidecar["mode"] == "add" and sidecar["hc"] == hc
            export_checks[name] = {
                "ocast_bytes": art["ocast"]["ocast_bytes"],
                "gguf_bytes": art["gguf"]["gguf_bytes"],
                "n_tensors": art["ocast"]["n_tensors"],
                "ocast_sha256_ok": parsed.sha256_ok,
            }

    return {
        "hc": hc,
        "ocast_dtype": ocast_dtype,
        "inc_diff_gt_cosine_per_layer": [round(c, 5) for c in cos_inc],
        "prompt_max_diff": prompt_max_diff,
        "mean_inc_diag_sample": ab_diag[target_layers[0]],
        "topk_kd_metrics": kd_metrics,
        "exports_verified": export_checks,
    }


def run_dry_run_synthetic() -> dict[str, Any]:
    res_hc4 = _run_one_synthetic_case(hc=4, d=16, ocast_dtype="f32")
    res_hc1 = _run_one_synthetic_case(hc=1, d=32, ocast_dtype="bf16")
    return {
        "status": "OK",
        "dry_run_synthetic": "PASS",
        "cases": {
            "hc4_f32": res_hc4,
            "hc1_bf16": res_hc1,
        },
    }


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="lora_to_cvec.py",
        description="Distill a HuggingFace PEFT LoRA adapter into .ocast / .gguf control vectors.",
    )
    ap.add_argument(
        "--dry-run-synthetic",
        action="store_true",
        help="Run CPU-only synthetic self-test (no model download or GPU required)",
    )
    ap.add_argument("--model-dir", type=Path, default=None, help="Base HuggingFace model path or repo ID")
    ap.add_argument("--adapter-dir", type=Path, default=None, help="PEFT LoRA adapter directory")
    ap.add_argument("--calib-jsonl", type=Path, default=None, help="Calibration JSONL (prompt/response or messages)")
    ap.add_argument("--out-dir", type=Path, default=Path("./cvec_out"), help="Output directory")
    ap.add_argument("--methods", type=str, default="mean_diff,inc_diff,topk_kd",
                    help="Comma-separated subset of mean_diff,inc_diff,topk_kd")
    ap.add_argument("--layers", type=str, default="15-35", help="Target steering layers (e.g. 15-35)")
    ap.add_argument("--layers-attr", type=str, default=None,
                    help="Optional dotted attribute path to decoder layers (default: auto-detect)")
    ap.add_argument("--hc", type=int, default=1, help="Residual stream count (1 for standard, >1 for Hyper-Connections)")
    ap.add_argument("--arch-hint", type=str, default="llama", help="Architecture hint for exported bundle metadata")
    ap.add_argument("--max-calib", type=int, default=300, help="Max calibration examples to load")
    ap.add_argument("--max-length", type=int, default=4096, help="Max sequence length in tokens")
    ap.add_argument("--max-resp-tokens", type=int, default=1024, help="Max response tokens per example")
    ap.add_argument("--steer-cap", type=int, default=512, help="Max response tokens to steer per trajectory")
    ap.add_argument("--topk", type=int, default=64, help="Top-K teacher logits retained for topk_kd")
    ap.add_argument("--action-boundary-weight", type=float, default=1.0,
                    help="Optional loss weight around row['action_pos'] tokens")
    ap.add_argument("--kd-epochs", type=int, default=4, help="Epochs for topk_kd optimization")
    ap.add_argument("--kd-lr", type=float, default=3e-3, help="AdamW learning rate for topk_kd")
    ap.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps for topk_kd")
    ap.add_argument("--rms-cap-ratio", type=float, default=0.15,
                    help="Max per-stream vector norm as fraction of base stream RMS (0 disables cap)")
    ap.add_argument("--warm-start-inc", action="store_true",
                    help="Warm-start topk_kd vectors from inc_diff")
    ap.add_argument("--export-format", choices=("both", "ocast", "gguf"), default="both",
                    help="Output format(s): both, ocast, or gguf")
    ap.add_argument("--ocast-dtype", choices=("f32", "bf16", "f16"), default="f32",
                    help="Tensor dtype for exported .ocast bundles")
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16",
                    help="Model load dtype for PyTorch")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="Pass trust_remote_code=True to HuggingFace loaders")
    ap.add_argument("--save-teacher-cache", action="store_true",
                    help="Persist teacher Top-K cache (.pt) inside out-dir")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if args.dry_run_synthetic:
        print(json.dumps(run_dry_run_synthetic(), indent=2))
        return 0

    if args.model_dir is None or args.adapter_dir is None or args.calib_jsonl is None:
        ap.error("--model-dir, --adapter-dir, and --calib-jsonl are required (or pass --dry-run-synthetic)")

    methods = {m.strip().lower() for m in args.methods.split(",") if m.strip()}
    unknown = methods - {"mean_diff", "inc_diff", "topk_kd"}
    if unknown:
        ap.error(f"Unknown method(s): {sorted(unknown)}")

    target_layers = parse_layers(args.layers)
    start_layer = min(target_layers)

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_dir), trust_remote_code=args.trust_remote_code
    )
    items = load_calib_jsonl(
        args.calib_jsonl,
        tokenizer,
        max_length=args.max_length,
        max_resp_tokens=args.max_resp_tokens,
        max_records=args.max_calib,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        torch_dtype=torch_dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=args.trust_remote_code,
    )
    if not torch.cuda.is_available():
        base_model.to(device)
    for p in base_model.parameters():
        p.requires_grad = False

    peft_model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    peft_model.eval()
    base_unwrapped = peft_model.get_base_model()
    dec_layers = find_decoder_layers(base_unwrapped, args.layers_attr)

    if max(target_layers) >= len(dec_layers):
        raise ValueError(f"Requested layer {max(target_layers)} >= model num_layers ({len(dec_layers)})")

    cap_layers = sorted(set(target_layers) | ({start_layer - 1} if start_layer > 0 else set()))
    h_ft_by_l: dict[int, list[torch.Tensor]] = {l: [] for l in cap_layers}
    h_base_by_l: dict[int, list[torch.Tensor]] = {l: [] for l in cap_layers}
    teacher_entries: list[TopKTeacherEntry] = []

    def _capture_pass(use_adapter: bool) -> None:
        buf: dict[int, torch.Tensor] = {}
        hooks = []
        for l in cap_layers:
            def _mk(li: int):
                def _hk(_m: nn.Module, _i: Any, o: Any) -> None:
                    h = o[0] if isinstance(o, tuple) else o
                    buf[li] = h.detach()
                return _hk
            hooks.append(dec_layers[l].register_forward_hook(_mk(l)))
        try:
            with torch.no_grad():
                if not use_adapter:
                    with peft_model.disable_adapter():
                        for it in items:
                            buf.clear()
                            ids = it.ids.to(device)
                            T = int(ids.shape[1])
                            lo = it.resp_start
                            hi = min(T, lo + args.steer_cap)
                            _ = peft_model(input_ids=ids)
                            for l in cap_layers:
                                h_base_by_l[l].append(buf[l][0, lo:hi].cpu())
                else:
                    for it in items:
                        buf.clear()
                        ids = it.ids.to(device)
                        T = int(ids.shape[1])
                        lo = it.resp_start
                        hi = min(T, lo + args.steer_cap)
                        out = peft_model(input_ids=ids)
                        for l in cap_layers:
                            h_ft_by_l[l].append(buf[l][0, lo:hi].cpu())
                        if "topk_kd" in methods and hi > lo + 1:
                            tk_i, tk_lp, tp, tw = extract_topk_teacher_distribution(
                                out.logits,
                                steer_lo=lo,
                                steer_hi=hi,
                                topk=args.topk,
                                action_pos=it.action_pos,
                                action_boundary_weight=args.action_boundary_weight,
                            )
                            teacher_entries.append(
                                TopKTeacherEntry(
                                    ids=it.ids.cpu(),
                                    resp_start=lo,
                                    steer_lo=lo,
                                    steer_hi=hi,
                                    topk_ids=tk_i,
                                    topk_logp=tk_lp,
                                    tail_prob=tp,
                                    token_weights=tw,
                                )
                            )
        finally:
            for hk in hooks:
                hk.remove()

    _capture_pass(use_adapter=True)
    _capture_pass(use_adapter=False)

    sample_h = h_base_by_l[target_layers[0]][0]
    total_width = int(sample_h.shape[-1]) * (int(sample_h.shape[-2]) if sample_h.ndim == 3 else 1)
    hc_streams = int(args.hc)
    if hc_streams < 1 or (total_width % hc_streams) != 0:
        raise ValueError(f"Activation width {total_width} is not divisible by --hc {hc_streams}")
    n_embd = total_width // hc_streams

    mean_vecs, inc_vecs, ab_diag = compute_mean_and_incremental_diffs(
        h_ft_by_l, h_base_by_l, target_layers, hc_streams=hc_streams, n_embd=n_embd
    )

    results: dict[str, Any] = {
        "status": "OK",
        "hc": hc_streams,
        "n_embd": n_embd,
        "layers": target_layers,
        "mean_inc_diag": ab_diag,
        "exports": {},
    }

    layer_tag = f"L{target_layers[0]}_{target_layers[-1]}"
    for mname, vecs in (("mean_diff", mean_vecs), ("inc_diff", inc_vecs)):
        if mname in methods:
            results["exports"][mname] = export_vectors(
                vecs,
                args.out_dir / mname,
                f"cvec_{mname}_hc{hc_streams}_{layer_tag}",
                export_format=args.export_format,
                hc_streams=hc_streams,
                n_embd=n_embd,
                arch_hint=args.arch_hint,
                scale=1.0,
                ocast_dtype=args.ocast_dtype,
                metadata={"method": mname, "n_calib": len(items)},
            )

    if "topk_kd" in methods:
        if args.save_teacher_cache:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            cache_p = args.out_dir / f"teacher_top{args.topk}_kd_cache.pt"
            torch.save(teacher_entries, cache_p)
            results["kd_cache_bytes"] = cache_p.stat().st_size

        stream_rms = {
            l: torch.cat([x.float().reshape(-1, hc_streams, n_embd) for x in h_base_by_l[l]], dim=0)
            .norm(dim=-1)
            .mean(dim=0)
            for l in target_layers
        }
        with peft_model.disable_adapter():
            kd_vecs, kd_metrics = train_topk_soft_target_kd(
                base_unwrapped,
                dec_layers,
                teacher_entries,
                target_layers,
                stream_rms,
                hc_streams=hc_streams,
                n_embd=n_embd,
                epochs=args.kd_epochs,
                lr=args.kd_lr,
                rms_cap_ratio=args.rms_cap_ratio,
                grad_accum=args.grad_accum,
                device=device,
                warm_start_vecs=(inc_vecs if args.warm_start_inc else None),
                seed=args.seed,
            )
        results["topk_kd_metrics"] = kd_metrics
        results["exports"]["topk_kd"] = export_vectors(
            kd_vecs,
            args.out_dir / "topk_kd",
            f"cvec_topk_kd_hc{hc_streams}_{layer_tag}",
            export_format=args.export_format,
            hc_streams=hc_streams,
            n_embd=n_embd,
            arch_hint=args.arch_hint,
            scale=1.0,
            ocast_dtype=args.ocast_dtype,
            metadata={"method": "topk_kd", "n_calib": len(items), "topk": args.topk},
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = args.out_dir / "distill_summary.json"
    summary_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
