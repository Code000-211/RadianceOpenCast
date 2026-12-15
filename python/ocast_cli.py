#!/usr/bin/env python3
"""RadianceOpenCast `.ocast` v1 CLI (zero external dependencies — Python stdlib only).

Subcommands:
  inspect <file.ocast> [--json]
      Display header fields, flags, SHA-256 status, embedded policy summary, and tensor table.

  verify <file.ocast>
      Strictly validate magic, version, 256-B alignment, non-overlapping bounds, finite values,
      and the 32-B raw SHA-256 EOF trailer (exit 0 if valid, 1 if corrupt/tampered).

  set-default-profile <file.ocast> <profile> -o <out.ocast>
      Update `default_profile` in the embedded Policy JSON, re-align tensor table & payloads
      to 256 B, and recompute the 32-B SHA-256 trailer cleanly.

  from-gguf <in.gguf> [-j <in.json>] -o <out.ocast> [--emit-shim <out.shim.gguf>]
      Losslessly convert a CAST v3 `.gguf` + `.json` bundle into a SHA-256-verified `.ocast`
      bundle (preserving per-gate `tgate.mu`, `hc`, `arch_hint`, and multi-profile metadata).

  emit-shim <file.ocast> -o <out.shim.gguf>
      Emit a Stock Radiance 2.7.0-2.9.0+ compatible GGUF + JSON shim from a `.ocast` bundle.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any

OCAST_MAGIC = b"OCAST\x00\x00\x00"
OCAST_VERSION = 1
OCAST_VERSION_V2 = 2
OCAST_SUPPORTED_VERSIONS = (1, 2)
OCAST_ALIGN = 256
OCAST_HEADER_FMT = "<8sIIQQQIIQQ"
OCAST_HEADER_SIZE = struct.calcsize(OCAST_HEADER_FMT)  # 64
OCAST_TENSOR_FMT = "<28sBBH4IQQ"
OCAST_TENSOR_SIZE = struct.calcsize(OCAST_TENSOR_FMT)  # 64
OCAST_TRAILER_SIZE = 32

OCAST_FLAG_LOW_RANK = 1 << 0
OCAST_FLAG_MP_GATES = 1 << 1
OCAST_FLAG_MULTI_PROFILE = 1 << 2
OCAST_FLAG_V2_EXT = 1 << 3
OCAST_FLAG_V64_EXT = 1 << 4
OCAST_FLAG_V65_ML_ROUTER = 1 << 5

DTYPE_INFO: dict[int, tuple[str, int]] = {
    0: ("F32", 4),
    1: ("F16", 2),
    2: ("BF16", 2),
}


def _align256(n: int) -> int:
    return (int(n) + OCAST_ALIGN - 1) & ~(OCAST_ALIGN - 1)


def _decode_flags(flags: int) -> list[str]:
    names: list[str] = []
    if flags & OCAST_FLAG_LOW_RANK:
        names.append("low_rank")
    if flags & OCAST_FLAG_MP_GATES:
        names.append("mp_gates")
    if flags & OCAST_FLAG_MULTI_PROFILE:
        names.append("multi_profile")
    if flags & OCAST_FLAG_V2_EXT:
        names.append("v2_ext")
    if flags & OCAST_FLAG_V64_EXT:
        names.append("v64_ext")
    if flags & OCAST_FLAG_V65_ML_ROUTER:
        names.append("v65_ml_router")
    known = (
        OCAST_FLAG_LOW_RANK
        | OCAST_FLAG_MP_GATES
        | OCAST_FLAG_MULTI_PROFILE
        | OCAST_FLAG_V2_EXT
        | OCAST_FLAG_V64_EXT
        | OCAST_FLAG_V65_ML_ROUTER
    )
    unknown = flags & ~known
    if unknown:
        names.append(f"unknown(0x{unknown:x})")
    return names


@dataclass
class TensorEntry:
    name: str
    dtype_code: int
    dtype_name: str
    ndim: int
    dims: tuple[int, ...]
    data_offset: int
    byte_size: int


@dataclass
class ParsedOcast:
    file_size: int
    version: int
    flags: int
    policy_offset: int
    policy_size: int
    tensor_table_offset: int
    tensor_count: int
    reserved: int
    payload_offset: int
    total_payload_bytes: int
    sha256_expected: str
    sha256_actual: str
    sha256_ok: bool
    policy: dict[str, Any]
    tensors: list[TensorEntry]
    errors: list[str]


def _check_finite_bytes(buf: memoryview, dtype_code: int, name: str) -> str | None:
    if dtype_code == 0:  # F32
        for (v,) in struct.iter_unpack("<f", buf):
            if not math.isfinite(v):
                return f"tensor '{name}' contains non-finite F32 value"
    elif dtype_code == 1:  # F16 (exponent 0x1F == NaN/Inf)
        for (u,) in struct.iter_unpack("<H", buf):
            if (u & 0x7C00) == 0x7C00:
                return f"tensor '{name}' contains non-finite F16 value"
    elif dtype_code == 2:  # BF16 (exponent 0xFF == NaN/Inf)
        for (u,) in struct.iter_unpack("<H", buf):
            if (u & 0x7F80) == 0x7F80:
                return f"tensor '{name}' contains non-finite BF16 value"
    return None


def parse_ocast_file(path: str | Path, *, check_finite: bool = True) -> ParsedOcast:
    """Parse and strictly validate a `.ocast` v1 file using Python stdlib only."""
    p = Path(path)
    data = p.read_bytes()
    file_size = len(data)
    if file_size < OCAST_HEADER_SIZE + OCAST_TRAILER_SIZE:
        raise ValueError(f"truncated .ocast file ({file_size} bytes < {OCAST_HEADER_SIZE + OCAST_TRAILER_SIZE})")

    body = memoryview(data)[:-OCAST_TRAILER_SIZE]
    trailer = bytes(memoryview(data)[-OCAST_TRAILER_SIZE:])
    actual_digest = hashlib.sha256(body).digest()
    sha_ok = (actual_digest == trailer)

    errors: list[str] = []
    if not sha_ok:
        errors.append(
            f"SHA-256 mismatch: expected {trailer.hex()}, actual {actual_digest.hex()}"
        )

    (
        magic,
        version,
        flags,
        policy_offset,
        policy_size,
        tensor_table_offset,
        tensor_count,
        reserved,
        payload_offset,
        total_payload_bytes,
    ) = struct.unpack_from(OCAST_HEADER_FMT, body, 0)

    if magic != OCAST_MAGIC:
        errors.append(f"invalid magic {magic!r} (expected {OCAST_MAGIC!r})")
    if version not in OCAST_SUPPORTED_VERSIONS:
        errors.append(f"unsupported version {version} (expected one of {OCAST_SUPPORTED_VERSIONS})")
    if reserved != 0:
        errors.append(f"non-zero reserved header field ({reserved})")
    if policy_offset != OCAST_HEADER_SIZE:
        errors.append(f"policy_offset ({policy_offset}) != {OCAST_HEADER_SIZE}")
    if policy_offset + policy_size > len(body):
        errors.append(f"policy bounds ({policy_offset} + {policy_size}) exceed body ({len(body)})")

    expected_tbl_off = _align256(policy_offset + policy_size)
    if tensor_table_offset != expected_tbl_off or tensor_table_offset > len(body):
        errors.append(f"invalid tensor_table_offset ({tensor_table_offset}, expected {expected_tbl_off})")

    table_end = tensor_table_offset + tensor_count * OCAST_TENSOR_SIZE
    expected_pay_off = _align256(table_end)
    if payload_offset != expected_pay_off or table_end > len(body):
        errors.append(f"invalid payload_offset ({payload_offset}, expected {expected_pay_off}, body={len(body)})")
    if payload_offset + total_payload_bytes != len(body):
        errors.append(
            f"payload_offset({payload_offset}) + total_payload_bytes({total_payload_bytes}) != body({len(body)})"
        )

    policy: dict[str, Any] = {}
    if policy_offset + policy_size <= len(body):
        try:
            policy = json.loads(bytes(body[policy_offset : policy_offset + policy_size]).decode("utf-8"))
            if not isinstance(policy, dict):
                errors.append("embedded policy JSON is not a JSON object")
                policy = {}
        except Exception as exc:
            errors.append(f"invalid policy JSON: {exc}")

    tensors: list[TensorEntry] = []
    intervals: list[tuple[int, int, str]] = []
    seen_names: set[str] = set()

    if table_end <= len(body):
        for i in range(tensor_count):
            off = tensor_table_offset + i * OCAST_TENSOR_SIZE
            raw_name, dtype_code, ndim, pad, d0, d1, d2, d3, data_off, byte_size = struct.unpack_from(
                OCAST_TENSOR_FMT, body, off
            )
            try:
                name = raw_name.split(b"\x00", 1)[0].decode("ascii")
            except UnicodeDecodeError:
                name = f"<non-ascii-{i}>"
                errors.append(f"tensor entry {i}: non-ASCII name")

            if not name:
                errors.append(f"tensor entry {i}: empty name")
            elif name in seen_names:
                errors.append(f"duplicate tensor name '{name}'")
            seen_names.add(name)

            if pad != 0:
                errors.append(f"tensor '{name}': non-zero pad ({pad})")
            if dtype_code not in DTYPE_INFO:
                errors.append(f"tensor '{name}': unknown dtype code {dtype_code}")
                dtype_name, elem_size = f"UNK({dtype_code})", 0
            else:
                dtype_name, elem_size = DTYPE_INFO[dtype_code]

            if not (1 <= ndim <= 4):
                errors.append(f"tensor '{name}': invalid ndim {ndim}")
                dims = (d0, d1, d2, d3)
            else:
                all_d = (d0, d1, d2, d3)
                dims = all_d[:ndim]
                if any(d != 0 for d in all_d[ndim:]):
                    errors.append(f"tensor '{name}': unused dims {all_d[ndim:]} must be 0")
                if any(d == 0 for d in dims):
                    errors.append(f"tensor '{name}': zero dimension in {dims}")
                numel = 1
                for d in dims:
                    numel *= d
                if elem_size > 0 and byte_size != numel * elem_size:
                    errors.append(f"tensor '{name}': byte_size {byte_size} != expected {numel * elem_size}")

            if (data_off % OCAST_ALIGN) != 0:
                errors.append(f"tensor '{name}': data_offset {data_off} is not 256-B aligned")
            if data_off < payload_offset or data_off + byte_size > payload_offset + total_payload_bytes:
                errors.append(f"tensor '{name}': data bounds [{data_off}, {data_off + byte_size}) outside payload")
            else:
                intervals.append((data_off, data_off + byte_size, name))
                if check_finite and elem_size > 0 and byte_size > 0:
                    ferr = _check_finite_bytes(body[data_off : data_off + byte_size], dtype_code, name)
                    if ferr:
                        errors.append(ferr)

            tensors.append(TensorEntry(
                name=name,
                dtype_code=dtype_code,
                dtype_name=dtype_name,
                ndim=ndim,
                dims=dims,
                data_offset=data_off,
                byte_size=byte_size,
            ))

    # Non-overlapping payload interval check
    intervals.sort(key=lambda x: x[0])
    for idx in range(1, len(intervals)):
        prev_s, prev_e, prev_n = intervals[idx - 1]
        cur_s, cur_e, cur_n = intervals[idx]
        if cur_s < prev_e:
            errors.append(
                f"overlapping tensor payloads: '{prev_n}' [{prev_s}, {prev_e}) and '{cur_n}' [{cur_s}, {cur_e})"
            )

    # Embedded policy bounds & finiteness sanity checks (when verifying)
    if check_finite and isinstance(policy, dict) and policy:
        hc_val = policy.get("hc", 1)
        if not isinstance(hc_val, int) or isinstance(hc_val, bool) or not (1 <= hc_val <= 64):
            errors.append(f"policy hc ({hc_val!r}) out of range [1, 64]")
        sc_val = policy.get("scale", 1.0)
        if not isinstance(sc_val, (int, float)) or isinstance(sc_val, bool) or not math.isfinite(float(sc_val)):
            errors.append(f"policy scale ({sc_val!r}) must be finite")
        cast_p = policy.get("cast")
        if isinstance(cast_p, dict):
            for fname, lo, hi in (("n_routes", 0, 16), ("n_experts", 0, 16), ("low_rank_rank", 0, 8), ("ood_rank", 0, 256)):
                if fname in cast_p:
                    v = cast_p[fname]
                    if not isinstance(v, int) or isinstance(v, bool) or not (lo <= v <= hi):
                        errors.append(f"policy cast.{fname} ({v!r}) out of range [{lo}, {hi}]")
            n_exp = cast_p.get("n_experts")
            if isinstance(n_exp, int) and isinstance(cast_p.get("route_map"), list):
                for ri, row in enumerate(cast_p["route_map"]):
                    if isinstance(row, list):
                        for ci, ex in enumerate(row):
                            if isinstance(ex, int) and (ex < -1 or ex >= n_exp):
                                errors.append(f"policy cast.route_map[{ri}][{ci}]={ex} out of [-1, {n_exp})")
        tg_p = policy.get("token_gates")
        if isinstance(tg_p, dict) and "k_protos" in tg_p:
            kp = tg_p["k_protos"]
            if not isinstance(kp, int) or isinstance(kp, bool) or not (1 <= kp <= 8):
                errors.append(f"policy token_gates.k_protos ({kp!r}) out of range [1, 8]")

    return ParsedOcast(
        file_size=file_size,
        version=version,
        flags=flags,
        policy_offset=policy_offset,
        policy_size=policy_size,
        tensor_table_offset=tensor_table_offset,
        tensor_count=tensor_count,
        reserved=reserved,
        payload_offset=payload_offset,
        total_payload_bytes=total_payload_bytes,
        sha256_expected=trailer.hex(),
        sha256_actual=actual_digest.hex(),
        sha256_ok=sha_ok,
        policy=policy,
        tensors=tensors,
        errors=errors,
    )


def cmd_inspect(args: argparse.Namespace) -> int:
    parsed = parse_ocast_file(args.file, check_finite=False)
    flag_names = _decode_flags(parsed.flags)
    pol = parsed.policy
    cast_cfg = pol.get("cast") or {}
    tg_cfg = pol.get("token_gates") or {}
    profiles = pol.get("profiles") or {}

    if args.json:
        out = {
            "file": str(args.file),
            "file_size": parsed.file_size,
            "version": parsed.version,
            "flags": parsed.flags,
            "flag_names": flag_names,
            "sha256_ok": parsed.sha256_ok,
            "sha256": parsed.sha256_actual,
            "policy_offset": parsed.policy_offset,
            "policy_size": parsed.policy_size,
            "tensor_table_offset": parsed.tensor_table_offset,
            "tensor_count": parsed.tensor_count,
            "payload_offset": parsed.payload_offset,
            "total_payload_bytes": parsed.total_payload_bytes,
            "policy_summary": {
                "arch_hint": pol.get("arch_hint"),
                "hc": pol.get("hc"),
                "layer_range": pol.get("layer_range"),
                "default_profile": pol.get("default_profile"),
                "profiles": list(profiles.keys()),
                "auto_select": pol.get("auto_select"),
                "n_routes": cast_cfg.get("n_routes"),
                "n_experts": cast_cfg.get("n_experts"),
                "ood_rank": cast_cfg.get("ood_rank"),
                "ood_max_dist": cast_cfg.get("ood_max_dist"),
                "min_margin": cast_cfg.get("min_margin"),
                "low_rank_rank": cast_cfg.get("low_rank_rank"),
                "k_protos": tg_cfg.get("k_protos"),
                "use_stream_mean_cos": tg_cfg.get("use_stream_mean_cos"),
                "n_gates": len(tg_cfg.get("gates") or []),
            },
            "tensors": [
                {
                    "name": t.name,
                    "dtype": t.dtype_name,
                    "dims": list(t.dims),
                    "data_offset": t.data_offset,
                    "byte_size": t.byte_size,
                }
                for t in parsed.tensors
            ],
            "errors": parsed.errors,
        }
        print(json.dumps(out, indent=2))
        return 0 if not parsed.errors else 1

    print(f"File:                {args.file} ({parsed.file_size:,} bytes)")
    print(f"Header:              OCAST v{parsed.version} | flags=0x{parsed.flags:x} ({', '.join(flag_names) or 'none'})")
    print(f"SHA-256:             {'OK' if parsed.sha256_ok else 'MISMATCH'} ({parsed.sha256_actual})")
    print(
        f"Layout:              policy=[{parsed.policy_offset}, +{parsed.policy_size}), "
        f"table=@{parsed.tensor_table_offset} ({parsed.tensor_count} entries), "
        f"payload=@{parsed.payload_offset} ({parsed.total_payload_bytes:,} B)"
    )
    print("Policy Summary:")
    print(f"  arch_hint / hc:    {pol.get('arch_hint')} / hc={pol.get('hc')} | layers={pol.get('layer_range')}")
    print(f"  default_profile:   {pol.get('default_profile')} | profiles={list(profiles.keys())}")
    print(f"  auto_select:       {pol.get('auto_select')}")
    print(
        f"  routes / experts:  n_routes={cast_cfg.get('n_routes')}, n_experts={cast_cfg.get('n_experts')}, "
        f"low_rank_rank={cast_cfg.get('low_rank_rank', 0)}"
    )
    print(
        f"  OOD / margin:      ood_rank={cast_cfg.get('ood_rank', 0)}, "
        f"ood_max_dist={cast_cfg.get('ood_max_dist', 0.0)}, min_margin={cast_cfg.get('min_margin', 0.0)}"
    )
    print(
        f"  token_gates:       n_gates={len(tg_cfg.get('gates') or [])}, "
        f"k_protos={tg_cfg.get('k_protos', 1)}, use_stream_mean_cos={tg_cfg.get('use_stream_mean_cos', False)}"
    )
    print(f"\nTensors ({len(parsed.tensors)}):")
    print(f"  {'NAME':<26} {'DTYPE':<5} {'DIMS':<20} {'OFFSET':>12} {'BYTES':>12}")
    for t in parsed.tensors:
        dims_s = "x".join(str(d) for d in t.dims)
        print(f"  {t.name:<26} {t.dtype_name:<5} {dims_s:<20} {t.data_offset:>12} {t.byte_size:>12}")
    if parsed.errors:
        print("\nValidation Errors:")
        for e in parsed.errors:
            print(f"  - {e}")
        return 1
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    try:
        parsed = parse_ocast_file(args.file, check_finite=True)
    except Exception as exc:
        print(f"FAIL: {args.file}: {exc}", file=sys.stderr)
        return 1
    if parsed.errors:
        print(f"FAIL: {args.file} ({len(parsed.errors)} error(s)):", file=sys.stderr)
        for err in parsed.errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(
        f"OK: {args.file} (OCAST v{parsed.version}, {parsed.tensor_count} tensors, "
        f"{parsed.file_size:,} bytes, sha256={parsed.sha256_actual[:16]}...)"
    )
    return 0


def cmd_set_default_profile(args: argparse.Namespace) -> int:
    in_p = Path(args.file)
    out_p = Path(args.output)
    parsed = parse_ocast_file(in_p, check_finite=False)
    if parsed.errors:
        print(f"FAIL: input {in_p} failed verification:", file=sys.stderr)
        for err in parsed.errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    profiles = parsed.policy.get("profiles") or {}
    if not isinstance(profiles, dict) or args.profile not in profiles:
        avail = sorted(profiles.keys()) if isinstance(profiles, dict) else []
        print(
            f"FAIL: profile '{args.profile}' not found in {in_p} (available: {avail})",
            file=sys.stderr,
        )
        return 1

    new_policy = dict(parsed.policy)
    new_policy["default_profile"] = args.profile
    if isinstance(new_policy.get("auto_select"), dict):
        auto_sel = dict(new_policy["auto_select"])
        auto_sel["default"] = args.profile
        new_policy["auto_select"] = auto_sel

    policy_bytes = json.dumps(new_policy, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    raw_in = in_p.read_bytes()

    M = len(parsed.tensors)
    policy_offset = OCAST_HEADER_SIZE
    policy_size = len(policy_bytes)
    tensor_table_offset = _align256(policy_offset + policy_size)
    payload_offset = _align256(tensor_table_offset + M * OCAST_TENSOR_SIZE)

    dir_entries = bytearray()
    payload_chunks: list[bytes] = []
    cur_rel = 0

    for t in parsed.tensors:
        raw_tensor = raw_in[t.data_offset : t.data_offset + t.byte_size]
        new_data_off = payload_offset + cur_rel
        padded_len = _align256(t.byte_size)
        pad_bytes = padded_len - t.byte_size

        dims4 = list(t.dims) + [0] * (4 - len(t.dims))
        dir_entries += struct.pack(
            OCAST_TENSOR_FMT,
            t.name.encode("ascii").ljust(28, b"\x00"),
            t.dtype_code,
            t.ndim,
            0,
            dims4[0], dims4[1], dims4[2], dims4[3],
            new_data_off,
            t.byte_size,
        )
        payload_chunks.append(raw_tensor)
        if pad_bytes > 0:
            payload_chunks.append(b"\x00" * pad_bytes)
        cur_rel += padded_len

    total_payload_bytes = cur_rel
    header = struct.pack(
        OCAST_HEADER_FMT,
        OCAST_MAGIC,
        parsed.version,
        parsed.flags,
        policy_offset,
        policy_size,
        tensor_table_offset,
        M,
        0,
        payload_offset,
        total_payload_bytes,
    )

    body = bytearray()
    body += header
    body += policy_bytes
    body += b"\x00" * (tensor_table_offset - len(body))
    body += dir_entries
    body += b"\x00" * (payload_offset - len(body))
    for chunk in payload_chunks:
        body += chunk

    digest = hashlib.sha256(body).digest()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as fh:
        fh.write(body)
        fh.write(digest)

    # Self-verify rewritten output
    recheck = parse_ocast_file(out_p, check_finite=False)
    if recheck.errors:
        print(f"FAIL: rewritten {out_p} failed self-verification: {recheck.errors}", file=sys.stderr)
        return 1
    print(
        f"OK: wrote {out_p} with default_profile='{args.profile}' "
        f"({recheck.file_size:,} bytes, sha256={recheck.sha256_actual[:16]}...)"
    )
    return 0


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _align32(x: int) -> int:
    return (x + 31) & ~31


def _normalize_gate_slices_f32(raw_bytes: bytes, n_gates: int, hn: int) -> bytes:
    """Unit-normalize each gate's `[hc * E]` F32 condition slice if `|norm - 1| > 1e-6`."""
    slice_len = hn * 4
    if len(raw_bytes) != n_gates * slice_len or hn <= 0:
        return raw_bytes
    out = bytearray()
    for g in range(n_gates):
        off = g * slice_len
        vals = struct.unpack_from(f"<{hn}f", raw_bytes, off)
        norm = math.sqrt(sum(v * v for v in vals))
        if norm > 1e-12 and abs(norm - 1.0) > 1e-6:
            inv = 1.0 / norm
            out += struct.pack(f"<{hn}f", *(v * inv for v in vals))
        else:
            out += raw_bytes[off : off + slice_len]
    return bytes(out)


def _infer_bundle_hc(pol: dict[str, Any], tmap: dict[str, TensorEntry], n_gates: int) -> int:
    """Infer `hc` (1 or 4) from policy JSON or tensor dimensions for v3-derived `.ocast` bundles."""
    if pol.get("hc") is not None:
        return int(pol["hc"])
    if "router.mu" in tmap:
        rt = tmap["router.mu"]
        e_dim = int(rt.dims[-1])
        numel = 1
        for d in rt.dims:
            numel *= int(d)
        if e_dim > 0 and numel >= e_dim and (numel % e_dim) == 0:
            return int(numel // e_dim)
    if "tgate.mu" in tmap and n_gates >= 1:
        tt = tmap["tgate.mu"]
        e_dim = int(tt.dims[-1])
        numel = 1
        for d in tt.dims:
            numel *= int(d)
        if e_dim > 0 and numel >= e_dim and (numel % e_dim) == 0:
            rows = numel // e_dim
            if rows >= n_gates and (rows % n_gates) == 0:
                return int(rows // n_gates)
    return 1


def cmd_emit_shim(args: argparse.Namespace) -> int:
    """Emit a Stock Radiance 2.7.0+ compatible GGUF + JSON shim from a `.ocast` v1/v2 bundle.

    Stock Radiance 2.7.0-2.9.0+ requires a GGUF sidecar to enable `--control-vector on` and schedule
    `hc_cast_*` / `hc_token_gate_*` ops. At runtime, `opencast.so` overrides those ops on GPU
    using the full CAST v4 tensors loaded from `OPENCAST_BUNDLE=<file.ocast>`.
    """
    in_p = Path(args.file)
    out_gguf = Path(args.output)
    out_json = out_gguf.with_suffix(".json")

    parsed = parse_ocast_file(in_p, check_finite=False)
    if parsed.errors:
        print(f"FAIL: {in_p} is invalid:", file=sys.stderr)
        for e in parsed.errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    raw_in = in_p.read_bytes()
    pol = json.loads(json.dumps(parsed.policy))
    cast = pol.get("cast") or {}
    tg = pol.get("token_gates") or {}
    tmap = {t.name: t for t in parsed.tensors}
    n_gates = len(tg.get("gates") or [])
    hc = _infer_bundle_hc(pol, tmap, n_gates)

    # Build list of (gguf_name, gguf_dims_reversed_ne, f32_bytes)
    # Note: GGUF stores dimensions inner-to-outer (ne[0] = E = innermost dim).
    gguf_tensors: list[tuple[str, tuple[int, ...], bytes]] = []

    def _raw_f32(t: TensorEntry) -> bytes:
        raw_slice = raw_in[t.data_offset : t.data_offset + t.byte_size]
        if t.dtype_code == 0:  # F32
            return raw_slice
        if t.dtype_code == 1:  # F16 -> F32
            vals = struct.unpack(f"<{len(raw_slice) // 2}e", raw_slice)
            return struct.pack(f"<{len(vals)}f", *vals)
        if t.dtype_code == 2:  # BF16 -> F32
            u16s = struct.unpack(f"<{len(raw_slice) // 2}H", raw_slice)
            return struct.pack(f"<{len(u16s)}I", *(u << 16 for u in u16s))
        raise ValueError(f"emit-shim: unsupported dtype {t.dtype_name} for {t.name}")

    def _gguf_ne_2d(dims: tuple[int, ...]) -> tuple[int, ...]:
        """Flatten C-order [outer..., E] to GGUF 1D (E,) or 2D (E, prod(outer...)).
        Stock Radiance expects <= 2D tensors with ne[0] = n_embd and identical byte payload."""
        if len(dims) <= 1:
            return tuple(int(d) for d in dims)
        outer = 1
        for d in dims[:-1]:
            outer *= int(d)
        return (int(dims[-1]), outer)

    # Router & OOD tensors (emit at most one of router.ood_inv_std / router.ood_whiten per cvec.cpp)
    for tname in ("router.mu", "router.w", "router.ood_basis"):
        if tname in tmap:
            t = tmap[tname]
            gguf_tensors.append((tname, _gguf_ne_2d(t.dims), _raw_f32(t)))
    if "router.ood_inv_std" in tmap:
        t = tmap["router.ood_inv_std"]
        gguf_tensors.append(("router.ood_inv_std", _gguf_ne_2d(t.dims), _raw_f32(t)))
    elif "router.ood_whiten" in tmap:
        t = tmap["router.ood_whiten"]
        gguf_tensors.append(("router.ood_whiten", _gguf_ne_2d(t.dims), _raw_f32(t)))

    # Per-layer expert directions (synthesize from lowrank.u.<l> slice 0 if direction.<l> is absent)
    seen_dir_layers: set[int] = set()
    for t in parsed.tensors:
        if t.name.startswith("direction."):
            seen_dir_layers.add(int(t.name.split(".", 1)[1]))
            gguf_tensors.append((t.name, _gguf_ne_2d(t.dims), _raw_f32(t)))
    for t in parsed.tensors:
        if t.name.startswith("lowrank.u."):
            lid = int(t.name.split(".", 2)[2])
            if lid not in seen_dir_layers and len(t.dims) == 4:
                # lowrank.u.<l> has shape [n_experts, hc, r, E]; extract k=0 -> [E, n_experts * hc]
                X, lhc, r_dim, E = (int(d) for d in t.dims)
                raw_u = _raw_f32(t)
                u0 = bytearray()
                stride_s = r_dim * E * 4
                slice_e = E * 4
                for xh in range(X * lhc):
                    off = xh * stride_s
                    u0 += raw_u[off : off + slice_e]
                gguf_tensors.append((f"direction.{lid}", (E, X * lhc), bytes(u0)))
                seen_dir_layers.add(lid)

    # Token-gate tensors: lossless per-gate tgate.mu, unit-normalized tgate.c, and tgate.dir.*
    if "tgate.mu" in tmap:
        t = tmap["tgate.mu"]
        raw_mu = _raw_f32(t)
        E = int(t.dims[-1])
        numel_mu = len(raw_mu) // 4
        if n_gates >= 1:
            target_rows = hc * n_gates
            if numel_mu == target_rows * E:
                # Full per-gate tgate.mu (covers 3D [G, hc, E], v3-derived 2D [G*hc, E], and 1D [E] when G=1,hc=1).
                gguf_tensors.append(("tgate.mu", (E, target_rows), raw_mu))
            elif n_gates > 1 and numel_mu == hc * E:
                # Shared [hc, E] (or 1D [E] when hc=1) mu broadcast across all G gates.
                gguf_tensors.append(("tgate.mu", (E, target_rows), raw_mu * n_gates))
            elif hc > 1 and numel_mu == E:
                # Single-stream shared [E] mu broadcast across hc * G.
                gguf_tensors.append(("tgate.mu", (E, target_rows), raw_mu * target_rows))
            else:
                print(
                    f"FAIL: emit-shim: tgate.mu dims {t.dims} (numel={numel_mu}) incompatible with "
                    f"hc={hc}, n_gates={n_gates}, E={E}",
                    file=sys.stderr,
                )
                return 1
        else:
            gguf_tensors.append(("tgate.mu", _gguf_ne_2d(t.dims), raw_mu))

    if "tgate.c_mp" in tmap:
        t = tmap["tgate.c_mp"]  # shape [G, K, hc, E]
        G, K, thc, E = (int(d) for d in t.dims)
        raw_mp = _raw_f32(t)
        proto0 = bytearray()
        hn = thc * E
        stride_g = K * hn * 4
        slice_len = hn * 4
        for g in range(G):
            off = g * stride_g
            proto0 += raw_mp[off : off + slice_len]
        normed_p0 = _normalize_gate_slices_f32(bytes(proto0), G, hn)
        gguf_tensors.append(("tgate.c", (E, thc * G), normed_p0))
    elif "tgate.c" in tmap:
        t = tmap["tgate.c"]
        raw_c = _raw_f32(t)
        E = int(t.dims[-1])
        numel_c = len(raw_c) // 4
        if n_gates >= 1 and numel_c == hc * n_gates * E:
            normed_c = _normalize_gate_slices_f32(raw_c, n_gates, hc * E)
            gguf_tensors.append(("tgate.c", (E, hc * n_gates), normed_c))
        else:
            gguf_tensors.append(("tgate.c", _gguf_ne_2d(t.dims), raw_c))

    for t in parsed.tensors:
        if t.name.startswith("tgate.dir.") and not t.name.startswith("tgate.dir2."):
            gguf_tensors.append((t.name, _gguf_ne_2d(t.dims), _raw_f32(t)))

    # Minimal GGUF v3 header + metadata KVs matching Stock Radiance 2.7.0+ conventions.
    # Only emit controlvector.model_hint when arch_hint is explicitly present so non-Qwen4
    # bundles without arch_hint are never mis-stamped as "qwen4exp".
    raw_arch = pol.get("arch_hint")
    arch = str(raw_arch).strip() if isinstance(raw_arch, str) else ""
    per_stream_val = 1 if (hc > 1 or pol.get("mode") == "cast" or bool(tg)) else 0
    str_kvs = [
        ("general.architecture", "controlvector"),
    ]
    if arch:
        str_kvs.append(("controlvector.model_hint", arch))
    u32_kvs = [
        ("controlvector.per_stream", per_stream_val),
    ]
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(gguf_tensors), len(str_kvs) + len(u32_kvs))
    for k, v in str_kvs:
        buf += _gguf_str(k) + struct.pack("<I", 8) + _gguf_str(v)  # 8 = GGUF_TYPE_STRING
    for k, v in u32_kvs:
        buf += _gguf_str(k) + struct.pack("<II", 4, int(v))  # 4 = GGUF_TYPE_UINT32

    rel_off = 0
    for name, ne_dims, payload in gguf_tensors:
        buf += _gguf_str(name)
        buf += struct.pack("<I", len(ne_dims))
        for d in ne_dims:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", 0, rel_off)  # 0 = GGML_TYPE_F32
        rel_off = _align32(rel_off + len(payload))

    pad_hdr = _align32(len(buf)) - len(buf)
    buf += b"\x00" * pad_hdr
    for _, _, payload in gguf_tensors:
        buf += payload
        pad_t = _align32(len(payload)) - len(payload)
        if pad_t:
            buf += b"\x00" * pad_t

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    out_gguf.write_bytes(buf)

    # Propagate auto_select.tools -> cast.skip_answer_on_tools for Stock Radiance 2.9.0+
    profiles = pol.get("profiles") or {}
    auto_sel = pol.get("auto_select") or {}
    tools_prof = profiles.get(auto_sel.get("tools", "")) if isinstance(profiles, dict) else None
    if isinstance(tools_prof, dict) and tools_prof.get("skip_answer") and "skip_answer_on_tools" not in cast:
        cast["skip_answer_on_tools"] = True

    # Lower shim think_exit.min_think_tokens (and think_exit_by_effort[*].min_think_tokens) to the
    # minimum across think_exit_by_route so Stock Radiance 2.9.0 polls pid_u early enough for fast
    # routes (e.g. concise_direct at 128 tokens) while opencast.so's hc_token_gate_pid enforces each
    # route's true min_think_tokens, max_think_tokens, and pid_threshold on GPU.
    te_cfg = cast.get("think_exit")
    te_routes = cast.get("think_exit_by_route")
    if isinstance(te_cfg, dict) and isinstance(te_routes, dict) and te_routes:
        route_mins = [
            int(rc["min_think_tokens"])
            for rc in te_routes.values()
            if isinstance(rc, dict) and isinstance(rc.get("min_think_tokens"), (int, float))
        ]
        if route_mins:
            min_rt = min(route_mins)
            cur_min = int(te_cfg.get("min_think_tokens", min_rt))
            if min_rt < cur_min:
                te_cfg["min_think_tokens"] = min_rt
            te_eff = cast.get("think_exit_by_effort")
            if isinstance(te_eff, dict):
                for ec in te_eff.values():
                    if isinstance(ec, dict) and isinstance(ec.get("min_think_tokens"), (int, float)):
                        if min_rt < int(ec["min_think_tokens"]):
                            ec["min_think_tokens"] = min_rt

    # Stock 2.7.0+ compatible sidecar JSON (map v4/v6.4 modes -> geodesic_cosine_clamp;
    # keep think_exit_by_route & multi_stream_ttc stripped from top-level shim JSON).
    v64_modes = {
        "lowrank_geodesic",
        "subspace_project",
        "subspace_project_norm",
        "ortho_project",
        "rank2_ortho_project",
    }
    if "expert_inject_mode" in cast and isinstance(cast["expert_inject_mode"], list):
        had_v64_exp = any(m in v64_modes for m in cast["expert_inject_mode"])
        cast["expert_inject_mode"] = [
            "geodesic_cosine_clamp" if m in v64_modes else m
            for m in cast["expert_inject_mode"]
        ]
        if had_v64_exp and "expert_target_cos" not in cast:
            cast["expert_target_cos"] = [0.15 for _ in cast["expert_inject_mode"]]
    for k in (
        "low_rank_rank",
        "expert_lowrank_alpha",
        "expert_alpha",
        "temp_alpha_scaling",
        "entropy_backoff",
        "think_router_bias",
        "require_cond_latch",
        "cond_mode",
        "expert_guard_suspend_mask",
        "ml_router",
    ):
        cast.pop(k, None)

    gates_arr = tg.get("gates")
    if isinstance(gates_arr, list):
        any_ema_or_hyst = False
        any_nondefault_pid = False
        for gobj in gates_arr:
            if not isinstance(gobj, dict):
                continue
            if float(gobj.get("ema_alpha", 0.0) or 0.0) > 0.0 or ("hyst_tau_on" in gobj) or ("hyst_tau_off" in gobj):
                any_ema_or_hyst = True
            pobj = gobj.get("pid")
            if isinstance(pobj, dict) and (
                float(pobj.get("kp", 1.0)) != 1.0
                or float(pobj.get("ki", 0.0)) != 0.0
                or float(pobj.get("kd", 0.0)) != 0.0
                or float(pobj.get("gamma", 0.0)) != 0.0
                or float(pobj.get("i_max", 0.0)) != 0.0
            ):
                any_nondefault_pid = True
            if gobj.get("inject_mode") in v64_modes:
                gobj["inject_mode"] = "geodesic_cosine_clamp"
                if "target_cos" not in gobj and "target_proj" not in gobj:
                    gobj["target_cos"] = 0.15
            for gk in (
                "cond_probe",
                "require_cond_latch",
                "ema_alpha",
                "hyst_tau_on",
                "hyst_tau_off",
                "guard_suspend_mask",
                "inhibit",
            ):
                gobj.pop(gk, None)
        # Ensure Stock Radiance schedules hc_token_gate_pid when EMA/Hysteresis is used without PID.
        if any_ema_or_hyst and not any_nondefault_pid and gates_arr and isinstance(gates_arr[0], dict):
            gates_arr[0].setdefault(
                "pid",
                {"kp": 1.0, "ki": 0.0, "kd": 0.0, "gamma": 0.0, "i_max": 1.0},
            )

    for k in ("k_protos", "use_stream_mean_cos", "cond_mode", "inhibit_matrix"):
        tg.pop(k, None)
    for k in (
        "profiles",
        "default_profile",
        "auto_select",
        "think_exit_by_route",
        "temp_alpha_scaling",
        "entropy_backoff",
        "multi_stream_ttc",
    ):
        pol.pop(k, None)
    pol["per_stream"] = per_stream_val
    out_json.write_text(json.dumps(pol, indent=2) + "\n", encoding="utf-8")

    print(f"OK: wrote Stock Radiance 2.7.0 shim {out_gguf} ({len(buf):,} bytes, {len(gguf_tensors)} tensors) + {out_json}")
    return 0


def _parse_gguf_file(path: Path) -> tuple[dict[str, Any], list[tuple[str, tuple[int, ...], bytes]]]:
    """Zero-dependency GGUF v2/v3 reader returning `(metadata_kvs, [(name, ne_dims, f32_bytes), ...])`."""
    data = path.read_bytes()
    if len(data) < 24 or data[:4] != b"GGUF":
        raise ValueError(f"{path}: not a GGUF file (bad magic or truncated header)")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
    if version not in (2, 3):
        raise ValueError(f"{path}: unsupported GGUF version {version} (expected 2 or 3)")

    off = 24

    def _read_str() -> str:
        nonlocal off
        if off + 8 > len(data):
            raise ValueError(f"{path}: truncated GGUF string length at offset {off}")
        (slen,) = struct.unpack_from("<Q", data, off)
        off += 8
        if off + slen > len(data):
            raise ValueError(f"{path}: truncated GGUF string payload at offset {off}")
        s = data[off : off + slen].decode("utf-8", errors="replace")
        off += slen
        return s

    scalar_fmts: dict[int, tuple[str, int]] = {
        0: ("<B", 1),
        1: ("<b", 1),
        2: ("<H", 2),
        3: ("<h", 2),
        4: ("<I", 4),
        5: ("<i", 4),
        6: ("<f", 4),
        7: ("<?", 1),
        10: ("<Q", 8),
        11: ("<q", 8),
        12: ("<d", 8),
    }

    def _read_val(vtype: int) -> Any:
        nonlocal off
        if vtype == 8:
            return _read_str()
        if vtype == 9:
            if off + 12 > len(data):
                raise ValueError(f"{path}: truncated GGUF array header at offset {off}")
            elem_type, count = struct.unpack_from("<IQ", data, off)
            off += 12
            return [_read_val(elem_type) for _ in range(count)]
        if vtype not in scalar_fmts:
            raise ValueError(f"{path}: unknown GGUF KV value type {vtype} at offset {off}")
        fmt, sz = scalar_fmts[vtype]
        if off + sz > len(data):
            raise ValueError(f"{path}: truncated GGUF scalar value at offset {off}")
        (val,) = struct.unpack_from(fmt, data, off)
        off += sz
        return val

    kvs: dict[str, Any] = {}
    for _ in range(n_kv):
        key = _read_str()
        if off + 4 > len(data):
            raise ValueError(f"{path}: truncated GGUF KV type for '{key}'")
        (vtype,) = struct.unpack_from("<I", data, off)
        off += 4
        kvs[key] = _read_val(vtype)

    decls: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        tname = _read_str()
        if off + 4 > len(data):
            raise ValueError(f"{path}: truncated GGUF tensor ndims for '{tname}'")
        (ndims,) = struct.unpack_from("<I", data, off)
        off += 4
        if ndims < 1 or ndims > 4 or off + 8 * ndims + 12 > len(data):
            raise ValueError(f"{path}: invalid or truncated GGUF tensor header for '{tname}' (ndims={ndims})")
        ne = tuple(int(x) for x in struct.unpack_from(f"<{ndims}Q", data, off))
        off += 8 * ndims
        ggml_type, rel_off = struct.unpack_from("<IQ", data, off)
        off += 12
        decls.append((tname, ne, int(ggml_type), int(rel_off)))

    alignment = int(kvs.get("general.alignment", 32) or 32)
    if alignment < 1:
        alignment = 32
    data_base = ((off + alignment - 1) // alignment) * alignment

    mv = memoryview(data)
    tensors_out: list[tuple[str, tuple[int, ...], bytes]] = []
    for tname, ne, ggml_type, rel_off in decls:
        numel = 1
        for d in ne:
            numel *= int(d)
        abs_off = data_base + rel_off
        if ggml_type == 0:  # F32
            nbytes = numel * 4
            if abs_off + nbytes > len(data):
                raise ValueError(f"{path}: tensor '{tname}' F32 data out of bounds")
            raw_f32 = bytes(mv[abs_off : abs_off + nbytes])
        elif ggml_type == 1:  # F16 -> F32
            nbytes = numel * 2
            if abs_off + nbytes > len(data):
                raise ValueError(f"{path}: tensor '{tname}' F16 data out of bounds")
            vals = struct.unpack_from(f"<{numel}e", mv, abs_off)
            raw_f32 = struct.pack(f"<{numel}f", *vals)
        elif ggml_type == 30:  # BF16 -> F32
            nbytes = numel * 2
            if abs_off + nbytes > len(data):
                raise ValueError(f"{path}: tensor '{tname}' BF16 data out of bounds")
            u16s = struct.unpack_from(f"<{numel}H", mv, abs_off)
            raw_f32 = struct.pack(f"<{numel}I", *(u << 16 for u in u16s))
        else:
            raise ValueError(f"{path}: tensor '{tname}' uses unsupported ggml_type {ggml_type} (expected F32/F16/BF16)")
        ferr = _check_finite_bytes(memoryview(raw_f32), 0, tname)
        if ferr:
            raise ValueError(f"{path}: {ferr}")
        tensors_out.append((tname, ne, raw_f32))

    return kvs, tensors_out


def _build_default_profiles(
    cast_obj: dict[str, Any],
    default_profile: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    tebe = cast_obj.get("think_exit_by_effort")
    te_map = tebe if isinstance(tebe, dict) else {}
    te_low = dict(te_map.get("low") or {})
    if te_low:
        te_low["max_think_tokens"] = min(int(te_low.get("max_think_tokens", 1024)), 768)
    te_high = dict(te_map.get("high") or te_map.get("medium") or (cast_obj.get("think_exit") or {}))
    if not te_high:
        te_high = {
            "enabled": True,
            "min_think_tokens": 1536,
            "max_think_tokens": 4096,
            "pid_gate_index": 0,
            "pid_threshold": 0.40,
            "pid_full": 1.10,
            "reserve_output_tokens": 1024,
            "ramp_tokens": 384,
            "bias_start": 3.0,
            "bias_max": 22.0,
        }
    else:
        te_high["max_think_tokens"] = max(int(te_high.get("max_think_tokens", 4096)), 4096)

    profiles: dict[str, dict[str, Any]] = {
        "quality": {
            "scale": 1.0,
            "tgate_scale": 1.0,
            "skip_answer": False,
            "skip_think_steering": False,
            "answer_steering": True,
            "think_after": int(cast_obj.get("think_after", 192)),
        },
        "fast": {
            "scale": 1.0,
            "tgate_scale": 1.0,
            "skip_answer": False,
            "skip_think_steering": False,
            "answer_steering": True,
            "think_after": min(int(cast_obj.get("think_after", 192)), 96),
            **({"think_exit": te_low} if te_low else {}),
        },
        "agentic-safe": {
            "scale": 1.0,
            "tgate_scale": 1.0,
            "skip_answer": True,
            "skip_think_steering": True,
            "safety_only": True,
            "answer_steering": False,
            "think_after": int(cast_obj.get("think_after", 192)),
            "think_exit": te_high,
        },
    }
    auto_select = {
        "tools": "agentic-safe",
        "low_effort": "fast",
        "default": default_profile,
    }
    return profiles, auto_select


def _scrub_branding(obj: Any) -> Any:
    if isinstance(obj, str):
        # Keep exported .ocast policy JSON free of internal branding per format contract.
        out = obj
        for pat in ("OpenCAST", "OpenCast", "opencast", "OPENCAST"):
            out = out.replace(pat, "CAST")
        return out
    if isinstance(obj, list):
        return [_scrub_branding(x) for x in obj]
    if isinstance(obj, dict):
        return {_scrub_branding(str(k)): _scrub_branding(v) for k, v in obj.items()}
    return obj


def _write_ocast_container(
    out_p: Path,
    policy: dict[str, Any],
    tensors: dict[str, tuple[tuple[int, ...], bytes]],
    *,
    version: int = OCAST_VERSION,
    flags: int = 0,
) -> ParsedOcast:
    policy_bytes = json.dumps(policy, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    sorted_names = sorted(tensors.keys())
    M = len(sorted_names)
    policy_offset = OCAST_HEADER_SIZE
    policy_size = len(policy_bytes)
    tensor_table_offset = _align256(policy_offset + policy_size)
    payload_offset = _align256(tensor_table_offset + M * OCAST_TENSOR_SIZE)

    dir_entries = bytearray()
    payload_chunks: list[bytes] = []
    cur_rel = 0
    for name in sorted_names:
        nb = name.encode("ascii")
        if not (1 <= len(nb) <= 27):
            raise ValueError(f"tensor name '{name}' must be 1..27 ASCII bytes")
        dims, raw = tensors[name]
        if not (1 <= len(dims) <= 4):
            raise ValueError(f"tensor '{name}' ndim must be in 1..4, got {len(dims)}")
        numel = 1
        for d in dims:
            numel *= int(d)
        if len(raw) != numel * 4:
            raise ValueError(f"tensor '{name}' byte_size {len(raw)} != {numel * 4} for dims {dims}")
        dims4 = [int(d) for d in dims] + [0] * (4 - len(dims))
        data_off = payload_offset + cur_rel
        padded_len = _align256(len(raw))
        pad_bytes = padded_len - len(raw)
        dir_entries += struct.pack(
            OCAST_TENSOR_FMT,
            nb.ljust(28, b"\x00"),
            0,  # F32
            len(dims),
            0,
            dims4[0],
            dims4[1],
            dims4[2],
            dims4[3],
            data_off,
            len(raw),
        )
        payload_chunks.append(raw)
        if pad_bytes:
            payload_chunks.append(b"\x00" * pad_bytes)
        cur_rel += padded_len

    header = struct.pack(
        OCAST_HEADER_FMT,
        OCAST_MAGIC,
        int(version),
        int(flags),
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
    body += dir_entries
    body += b"\x00" * (payload_offset - len(body))
    for chunk in payload_chunks:
        body += chunk

    digest = hashlib.sha256(body).digest()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as fh:
        fh.write(body)
        fh.write(digest)
    return parse_ocast_file(out_p, check_finite=True)


def cmd_from_gguf(args: argparse.Namespace) -> int:
    """Losslessly convert a CAST v3 `.gguf` + `.json` bundle into a SHA-256-verified `.ocast` container."""
    in_gguf = Path(args.gguf)
    in_json = Path(args.json) if args.json else in_gguf.with_suffix(".json")
    out_ocast = Path(args.output)

    try:
        kvs, gguf_tensors = _parse_gguf_file(in_gguf)
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    if not gguf_tensors:
        print(f"FAIL: {in_gguf} contains 0 tensors", file=sys.stderr)
        return 1

    if in_json.exists():
        try:
            pol = json.loads(in_json.read_text(encoding="utf-8"))
            if not isinstance(pol, dict):
                print(f"FAIL: {in_json} root is not a JSON object", file=sys.stderr)
                return 1
        except Exception as exc:
            print(f"FAIL: invalid JSON sidecar {in_json}: {exc}", file=sys.stderr)
            return 1
    else:
        if args.json:
            print(f"FAIL: JSON sidecar {in_json} not found", file=sys.stderr)
            return 1
        pol = {
            "mode": str(kvs.get("cast.mode") or "project"),
            "scale": float(kvs.get("cast.default_scale", 1.0)),
        }

    pol = _scrub_branding(pol)
    pol.pop("per_stream", None)

    arch_hint = (
        str(args.arch_hint).strip()
        if args.arch_hint
        else str(pol.get("arch_hint") or kvs.get("controlvector.model_hint") or "").strip()
    )
    if arch_hint:
        pol["arch_hint"] = arch_hint

    mode = str(pol.get("mode") or kvs.get("cast.mode") or "cast")
    pol["mode"] = mode
    cast_obj = pol.get("cast") if isinstance(pol.get("cast"), dict) else {}
    tg_obj = pol.get("token_gates") if isinstance(pol.get("token_gates"), dict) else {}
    gates_list = tg_obj.get("gates") if isinstance(tg_obj.get("gates"), list) else []
    n_routes = int(cast_obj.get("n_routes", 0) or 0)
    n_experts = int(cast_obj.get("n_experts", 0) or 0)
    n_gates = len(gates_list)

    gt_map = {nm: (ne, raw) for nm, ne, raw in gguf_tensors}

    # Determine hidden dimension E from router.mu, direction.<l>, or tgate.mu (ne[0] in 2D GGUF).
    E = 0
    for probe_name in ("router.mu", "router.w", "tgate.mu", "tgate.c"):
        if probe_name in gt_map:
            E = int(gt_map[probe_name][0][0])
            break
    if E <= 0:
        for nm, ne, _ in gguf_tensors:
            if nm.startswith("direction.") or nm.startswith("tgate.dir."):
                E = int(ne[0])
                break
    if E <= 0:
        print(f"FAIL: could not determine hidden size E from {in_gguf}", file=sys.stderr)
        return 1

    def _cols_of(ne: tuple[int, ...], raw: bytes) -> int:
        numel = len(raw) // 4
        if numel < E or (numel % E) != 0:
            raise ValueError(f"tensor numel {numel} is not a positive multiple of E={E} (ne={ne})")
        return numel // E

    # Infer hc (1 or 4)
    try:
        if args.hc is not None:
            hc = int(args.hc)
        elif pol.get("hc") is not None:
            hc = int(pol["hc"])
        elif "router.mu" in gt_map:
            hc = _cols_of(*gt_map["router.mu"])
        elif n_experts > 0 and any(nm.startswith("direction.") for nm in gt_map):
            d_ne, d_raw = next(v for k, v in gt_map.items() if k.startswith("direction."))
            d_cols = _cols_of(d_ne, d_raw)
            hc = (d_cols // n_experts) if (d_cols >= n_experts and d_cols % n_experts == 0) else 1
        elif n_gates > 0 and "tgate.mu" in gt_map:
            m_cols = _cols_of(*gt_map["tgate.mu"])
            hc = (m_cols // n_gates) if (m_cols >= n_gates and m_cols % n_gates == 0) else 1
        elif int(kvs.get("controlvector.per_stream", 0) or 0) != 0:
            d_ne, d_raw = gguf_tensors[0][1], gguf_tensors[0][2]
            d_cols = _cols_of(d_ne, d_raw)
            hc = 4 if (d_cols >= 4 and d_cols % 4 == 0) else 1
        else:
            hc = 1
    except Exception as exc:
        print(f"FAIL: {in_gguf}: {exc}", file=sys.stderr)
        return 1

    pol["hc"] = hc
    hn = hc * E

    ocast_tensors: dict[str, tuple[tuple[int, ...], bytes]] = {}
    dir_layers: list[int] = []
    explicit_pg_dirs: set[tuple[int, int]] = set()
    combined_tgate_dirs: list[tuple[int, tuple[int, ...], bytes]] = []

    try:
        for nm, ne, raw in gguf_tensors:
            cols = _cols_of(ne, raw)
            if nm == "router.mu":
                if cols != hc:
                    raise ValueError(f"router.mu has {cols} rows, expected hc={hc}")
                ocast_tensors["router.mu"] = ((hc, E), raw)
            elif nm == "router.w":
                if n_routes <= 0:
                    if cols < hc or (cols % hc) != 0:
                        raise ValueError(f"router.w rows ({cols}) incompatible with hc={hc}")
                    n_routes = cols // hc
                if cols != n_routes * hc:
                    raise ValueError(f"router.w has {cols} rows, expected n_routes*hc={n_routes * hc}")
                ocast_tensors["router.w"] = ((n_routes, hc, E), raw)
            elif nm == "router.ood_basis":
                if cols < hc or (cols % hc) != 0:
                    raise ValueError(f"router.ood_basis rows ({cols}) not divisible by hc={hc}")
                ood_rank = cols // hc
                ocast_tensors["router.ood_basis"] = ((ood_rank, hc, E), raw)
                if isinstance(cast_obj, dict) and not cast_obj.get("ood_rank"):
                    cast_obj["ood_rank"] = ood_rank
            elif nm in ("router.ood_inv_std", "router.ood_whiten"):
                if cols != hc:
                    raise ValueError(f"{nm} has {cols} rows, expected hc={hc}")
                ocast_tensors["router.ood_inv_std"] = ((hc, E), raw)
            elif nm.startswith("direction."):
                lid = int(nm.split(".", 1)[1])
                dir_layers.append(lid)
                if mode == "cast" and n_experts > 0:
                    if cols != n_experts * hc:
                        raise ValueError(f"{nm} has {cols} rows, expected n_experts*hc={n_experts * hc}")
                    ocast_tensors[nm] = ((n_experts, hc, E), raw)
                else:
                    ocast_tensors[nm] = ((cols, E) if cols > 1 else (E,), raw)
            elif nm == "tgate.mu":
                if n_gates >= 1 and cols == n_gates * hc:
                    # Lossless per-gate [G, hc, E] preservation!
                    ocast_tensors["tgate.mu"] = ((n_gates, hc, E), raw)
                elif n_gates > 1 and cols == hc:
                    ocast_tensors["tgate.mu"] = ((n_gates, hc, E), raw * n_gates)
                else:
                    raise ValueError(f"tgate.mu has {cols} rows, expected n_gates*hc={n_gates * hc}")
            elif nm == "tgate.c":
                if n_gates < 1 or cols != n_gates * hc:
                    raise ValueError(f"tgate.c has {cols} rows, expected n_gates*hc={n_gates * hc}")
                normed_c = _normalize_gate_slices_f32(raw, n_gates, hn)
                ocast_tensors["tgate.c"] = ((n_gates, hc, E), normed_c)
            elif nm.startswith("tgate.dir.g"):
                rest = nm[len("tgate.dir.g") :]
                g_str, l_str = rest.split(".", 1)
                g_idx, lid = int(g_str), int(l_str)
                if cols != hc:
                    raise ValueError(f"{nm} has {cols} rows, expected hc={hc}")
                ocast_tensors[nm] = ((hc, E), raw)
                explicit_pg_dirs.add((g_idx, lid))
            elif nm.startswith("tgate.dir."):
                lid = int(nm[len("tgate.dir.") :])
                combined_tgate_dirs.append((lid, ne, raw))
            else:
                ocast_tensors[nm] = ((cols, E) if cols > 1 else (E,), raw)

        # Split any combined v3 `tgate.dir.<l>` [E, hc*n_gates] into canonical `tgate.dir.g<g>.<l>` [hc, E].
        if combined_tgate_dirs:
            tg_lr = tg_obj.get("layer_range") if isinstance(tg_obj.get("layer_range"), list) else None
            def_lo = int(tg_lr[0]) if (tg_lr and len(tg_lr) == 2) else (min(dir_layers) if dir_layers else 1)
            def_hi = int(tg_lr[1]) if (tg_lr and len(tg_lr) == 2) else (max(dir_layers) if dir_layers else 9999)
            slice_bytes = hn * 4
            for lid, ne, raw in combined_tgate_dirs:
                cols = _cols_of(ne, raw)
                if n_gates < 1 or cols != n_gates * hc:
                    raise ValueError(f"tgate.dir.{lid} has {cols} rows, expected n_gates*hc={n_gates * hc}")
                for g_idx in range(n_gates):
                    if (g_idx, lid) in explicit_pg_dirs:
                        continue
                    g_cfg = gates_list[g_idx] if (g_idx < len(gates_list) and isinstance(gates_list[g_idx], dict)) else {}
                    glr = g_cfg.get("layer_range") if isinstance(g_cfg.get("layer_range"), list) else None
                    glo = int(glr[0]) if (glr and len(glr) == 2) else def_lo
                    ghi = int(glr[1]) if (glr and len(glr) == 2) else def_hi
                    if glo <= lid <= ghi:
                        off_b = g_idx * slice_bytes
                        ocast_tensors[f"tgate.dir.g{g_idx}.{lid}"] = ((hc, E), raw[off_b : off_b + slice_bytes])
    except Exception as exc:
        print(f"FAIL: {in_gguf}: {exc}", file=sys.stderr)
        return 1

    if dir_layers and "layer_range" not in pol:
        pol["layer_range"] = [min(dir_layers), max(dir_layers)]

    if n_gates > 0 and isinstance(tg_obj, dict):
        tg_obj.setdefault("k_protos", 1)
        gate_layers = [
            int(g["gate_layer"])
            for g in gates_list
            if isinstance(g, dict) and isinstance(g.get("gate_layer"), (int, float))
        ]
        if gate_layers and "gate_layer" not in tg_obj:
            tg_obj["gate_layer"] = min(gate_layers)
        pol["token_gates"] = tg_obj

    flags = 0
    default_prof = str(args.default_profile or pol.get("default_profile") or "quality")
    if mode == "cast" and not args.no_default_profiles and not isinstance(pol.get("profiles"), dict):
        profiles, auto_select = _build_default_profiles(cast_obj, default_prof)
        pol["profiles"] = profiles
        pol["auto_select"] = auto_select
        pol["default_profile"] = default_prof
    if isinstance(pol.get("profiles"), dict) and pol["profiles"]:
        flags |= OCAST_FLAG_MULTI_PROFILE

    has_v2 = any(
        isinstance(cast_obj, dict) and cast_obj.get(k) is not None
        for k in ("think_exit_by_route", "temp_alpha_scaling", "entropy_backoff", "multi_stream_ttc")
    )
    ver = OCAST_VERSION_V2 if has_v2 else OCAST_VERSION
    if ver >= OCAST_VERSION_V2:
        flags |= OCAST_FLAG_V2_EXT

    try:
        recheck = _write_ocast_container(out_ocast, pol, ocast_tensors, version=ver, flags=flags)
    except Exception as exc:
        print(f"FAIL: writing {out_ocast}: {exc}", file=sys.stderr)
        return 1

    if recheck.errors:
        print(f"FAIL: generated {out_ocast} failed self-verification: {recheck.errors}", file=sys.stderr)
        return 1

    print(
        f"OK: converted {in_gguf} -> {out_ocast} "
        f"(v{recheck.version}, arch={pol.get('arch_hint') or '<none>'}, hc={hc}, E={E}, "
        f"routes={n_routes}, experts={n_experts}, gates={n_gates}, "
        f"{recheck.tensor_count} tensors, {recheck.file_size:,} bytes, sha256={recheck.sha256_actual[:16]}...)"
    )

    if args.emit_shim:
        shim_ns = argparse.Namespace(file=str(out_ocast), output=str(args.emit_shim))
        return cmd_emit_shim(shim_ns)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ocast_cli.py", description="Inspect, verify, convert, and configure .ocast v1/v2 bundles.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect header, flags, policy summary, and tensor table")
    p_ins.add_argument("file", help="Path to .ocast file")
    p_ins.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_ins.set_defaults(func=cmd_inspect)

    p_ver = sub.add_parser("verify", help="Strictly verify .ocast binary layout, alignment, finite values, and SHA-256")
    p_ver.add_argument("file", help="Path to .ocast file")
    p_ver.set_defaults(func=cmd_verify)

    p_prof = sub.add_parser("set-default-profile", help="Update default_profile and re-sign .ocast bundle")
    p_prof.add_argument("file", help="Input .ocast file")
    p_prof.add_argument("profile", help="Target profile name (e.g. quality, fast, agentic-safe)")
    p_prof.add_argument("-o", "--output", required=True, help="Output .ocast file path")
    p_prof.set_defaults(func=cmd_set_default_profile)

    p_conv = sub.add_parser("from-gguf", help="Losslessly convert a CAST v3 GGUF+JSON bundle into a .ocast container")
    p_conv.add_argument("gguf", help="Input CAST v3 .gguf file")
    p_conv.add_argument("-j", "--json", default="", help="Optional sidecar .json path (default: <gguf>.json)")
    p_conv.add_argument("-o", "--output", required=True, help="Output .ocast file path")
    p_conv.add_argument("--arch-hint", default="", help="Override arch_hint (default: from JSON or GGUF controlvector.model_hint)")
    p_conv.add_argument("--hc", type=int, default=None, help="Override hyper-connection stream count (1 or 4)")
    p_conv.add_argument("--default-profile", default="quality", help="Default multi-profile name (default: quality)")
    p_conv.add_argument("--no-default-profiles", action="store_true", help="Do not inject default quality/fast/agentic-safe profiles")
    p_conv.add_argument("--emit-shim", default="", help="Optionally also emit Stock Radiance GGUF+JSON shim to this .gguf path")
    p_conv.set_defaults(func=cmd_from_gguf)

    p_shim = sub.add_parser("emit-shim", help="Generate Stock Radiance 2.7.0+ GGUF+JSON shim for out-of-tree OPENCAST_BUNDLE execution")
    p_shim.add_argument("file", help="Input .ocast file")
    p_shim.add_argument("-o", "--output", required=True, help="Output .gguf shim path (also writes matching .json)")
    p_shim.set_defaults(func=cmd_emit_shim)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
