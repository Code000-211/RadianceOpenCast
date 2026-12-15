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
    known = OCAST_FLAG_LOW_RANK | OCAST_FLAG_MP_GATES | OCAST_FLAG_MULTI_PROFILE | OCAST_FLAG_V2_EXT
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


def cmd_emit_shim(args: argparse.Namespace) -> int:
    """Emit a Stock Radiance 2.7.0 compatible GGUF + JSON shim from a `.ocast` v1 bundle.

    Stock Radiance 2.7.0 requires a GGUF sidecar to enable `--control-vector on` and schedule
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
    hc = int(pol.get("hc", 1))

    # Build list of (gguf_name, gguf_dims_reversed_ne, f32_bytes)
    # Note: GGUF stores dimensions inner-to-outer (ne[0] = E = innermost dim).
    tmap = {t.name: t for t in parsed.tensors}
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

    # Router & OOD tensors
    for tname in ("router.mu", "router.w", "router.ood_basis", "router.ood_inv_std"):
        if tname in tmap:
            t = tmap[tname]
            gguf_tensors.append((tname, _gguf_ne_2d(t.dims), _raw_f32(t)))

    # Per-layer expert directions
    for t in parsed.tensors:
        if t.name.startswith("direction."):
            gguf_tensors.append((t.name, _gguf_ne_2d(t.dims), _raw_f32(t)))

    # Token-gate tensors: tgate.mu, tgate.c (prototype 0 slice of tgate.c_mp, unit-normalized), tgate.dir.g<g>.<l>
    n_gates = len(tg.get("gates") or [])
    if "tgate.mu" in tmap:
        t = tmap["tgate.mu"]
        raw_mu = _raw_f32(t)
        if len(t.dims) == 2 and n_gates > 1:
            # Broadcast shared [hc, E] mu to [E, hc * G] as required by Stock Radiance 2.7.0.
            thc, E = int(t.dims[0]), int(t.dims[1])
            gguf_tensors.append(("tgate.mu", (E, thc * n_gates), raw_mu * n_gates))
        else:
            gguf_tensors.append(("tgate.mu", _gguf_ne_2d(t.dims), raw_mu))
    if "tgate.c_mp" in tmap:
        t = tmap["tgate.c_mp"]  # shape [G, K, hc, E]
        G, K, thc, E = t.dims
        raw_mp = _raw_f32(t)
        proto0 = bytearray()
        hn = thc * E
        stride_g = K * hn * 4
        slice_len = hn * 4
        for g in range(G):
            off = g * stride_g
            vals = struct.unpack(f"<{hn}f", raw_mp[off : off + slice_len])
            norm = math.sqrt(sum(v * v for v in vals))
            if norm > 1e-12 and abs(norm - 1.0) > 1e-6:
                inv = 1.0 / norm
                proto0 += struct.pack(f"<{hn}f", *(v * inv for v in vals))
            else:
                proto0 += raw_mp[off : off + slice_len]
        gguf_tensors.append(("tgate.c", (E, thc * G), bytes(proto0)))
    elif "tgate.c" in tmap:
        t = tmap["tgate.c"]
        gguf_tensors.append(("tgate.c", _gguf_ne_2d(t.dims), _raw_f32(t)))

    for t in parsed.tensors:
        if t.name.startswith("tgate.dir.g"):
            gguf_tensors.append((t.name, _gguf_ne_2d(t.dims), _raw_f32(t)))

    # Minimal GGUF v3 header + metadata KVs matching Stock Radiance 2.7.0 conventions.
    # Stock Radiance 2.7.0 requires controlvector.per_stream=1 for cast mode / token_gates (even when hc==1).
    arch = str(pol.get("arch_hint") or "qwen4exp")
    per_stream_val = 1 if (hc > 1 or pol.get("mode") == "cast" or bool(tg)) else 0
    str_kvs = [
        ("general.architecture", "controlvector"),
        ("controlvector.model_hint", arch),
    ]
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

    # Stock 2.7.0+ compatible sidecar JSON (map lowrank_geodesic -> geodesic_cosine_clamp;
    # keep think_exit_by_route & multi_stream_ttc in `cast`, ignored on 2.7-2.9 and active on 2.9+ TTC)
    if "expert_inject_mode" in cast and isinstance(cast["expert_inject_mode"], list):
        cast["expert_inject_mode"] = [
            "geodesic_cosine_clamp" if m == "lowrank_geodesic" else m
            for m in cast["expert_inject_mode"]
        ]
    for k in (
        "low_rank_rank",
        "expert_lowrank_alpha",
        "expert_alpha",
        "temp_alpha_scaling",
        "entropy_backoff",
    ):
        cast.pop(k, None)
    for k in ("k_protos", "use_stream_mean_cos"):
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ocast_cli.py", description="Inspect, verify, and configure .ocast v1/v2 bundles.")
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

    p_shim = sub.add_parser("emit-shim", help="Generate Stock Radiance 2.7.0 GGUF+JSON shim for out-of-tree OPENCAST_BUNDLE execution")
    p_shim.add_argument("file", help="Input .ocast file")
    p_shim.add_argument("-o", "--output", required=True, help="Output .gguf shim path (also writes matching .json)")
    p_shim.set_defaults(func=cmd_emit_shim)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
