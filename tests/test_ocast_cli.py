#!/usr/bin/env python3
"""Zero-dependency unit & regression tests for `python/ocast_cli.py`."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
import ocast_cli  # noqa: E402


def _make_v3_gguf(
    path: Path,
    tensors: list[tuple[str, tuple[int, ...], bytes]],
    *,
    arch_hint: str = "",
    per_stream: int = 1,
) -> None:
    str_kvs = [("general.architecture", "controlvector")]
    if arch_hint:
        str_kvs.append(("controlvector.model_hint", arch_hint))
    u32_kvs = [("controlvector.per_stream", int(per_stream))]

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(str_kvs) + len(u32_kvs))
    for k, v in str_kvs:
        buf += ocast_cli._gguf_str(k) + struct.pack("<I", 8) + ocast_cli._gguf_str(v)
    for k, v in u32_kvs:
        buf += ocast_cli._gguf_str(k) + struct.pack("<II", 4, int(v))

    rel_off = 0
    for name, ne, payload in tensors:
        buf += ocast_cli._gguf_str(name) + struct.pack("<I", len(ne))
        for d in ne:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", 0, rel_off)
        rel_off = ocast_cli._align32(rel_off + len(payload))

    pad_hdr = ocast_cli._align32(len(buf)) - len(buf)
    buf += b"\x00" * pad_hdr
    for _, _, payload in tensors:
        buf += payload
        pad_t = ocast_cli._align32(len(payload)) - len(payload)
        if pad_t:
            buf += b"\x00" * pad_t
    path.write_bytes(buf)


class TestOcastCli(unittest.TestCase):
    def test_emit_shim_lossless_per_gate_tgate_mu_hc1_and_hc4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            E = 32
            G = 3
            distinct_mu_hc1 = b"".join(
                struct.pack(f"<{E}f", *[(g + 1) * 10.0 + i * 0.1 for i in range(E)])
                for g in range(G)
            )
            distinct_c_hc1 = b"".join(
                struct.pack(f"<{E}f", *[2.0 if i == g else 0.0 for i in range(E)])
                for g in range(G)
            )
            pol = {
                "mode": "cast",
                "scale": 1.0,
                "layer_range": [10, 11],
                "cast": {
                    "router_layer": 10,
                    "n_routes": 2,
                    "n_experts": 2,
                    "think_after": 64,
                    "router_bias": [0.0, 0.0],
                    "route_map": [[-1, 0, 0], [-1, 1, 1]],
                    "route_names": ["r0", "r1"],
                },
                "token_gates": {
                    "scale": 1.0,
                    "layer_range": [10, 11],
                    "gates": [
                        {"name": "g0", "gate_layer": 10, "layer_range": [10, 11], "tau_lo": 0.1, "tau_hi": 0.3},
                        {"name": "g1", "gate_layer": 11, "layer_range": [11, 11], "tau_lo": 0.1, "tau_hi": 0.3},
                        {"name": "g2", "gate_layer": 9, "layer_range": [10, 10], "tau_lo": 0.1, "tau_hi": 0.3},
                    ],
                },
            }
            for tag, mu_dims in [("2d_v3", (G, E)), ("3d_v4", (G, 1, E))]:
                ts = {
                    "router.mu": ((1, E), struct.pack(f"<{E}f", *[0.5] * E)),
                    "router.w": ((2, 1, E), struct.pack(f"<{2 * E}f", *[0.25] * (2 * E))),
                    "direction.10": ((2, 1, E), struct.pack(f"<{2 * E}f", *[0.1] * (2 * E))),
                    "direction.11": ((2, 1, E), struct.pack(f"<{2 * E}f", *[0.1] * (2 * E))),
                    "tgate.mu": (mu_dims, distinct_mu_hc1),
                    "tgate.c": (mu_dims, distinct_c_hc1),
                    "tgate.dir.g0.10": ((1, E), struct.pack(f"<{E}f", *[0.1] * E)),
                    "tgate.dir.g0.11": ((1, E), struct.pack(f"<{E}f", *[0.1] * E)),
                    "tgate.dir.g1.11": ((1, E), struct.pack(f"<{E}f", *[0.1] * E)),
                    "tgate.dir.g2.10": ((1, E), struct.pack(f"<{E}f", *[0.1] * E)),
                }
                oc_p = tmp / f"hc1_{tag}.ocast"
                sh_p = tmp / f"hc1_{tag}.shim.gguf"
                ocast_cli._write_ocast_container(oc_p, pol, ts)
                self.assertEqual(ocast_cli.main(["emit-shim", str(oc_p), "-o", str(sh_p)]), 0)
                skvs, sts = ocast_cli._parse_gguf_file(sh_p)
                smap = {nm: (ne, raw) for nm, ne, raw in sts}
                # Missing arch_hint must NOT default to "qwen4exp"!
                self.assertNotIn("controlvector.model_hint", skvs)
                self.assertEqual(smap["tgate.mu"][0], (E, G))
                self.assertEqual(smap["tgate.mu"][1], distinct_mu_hc1)
                c_vals = struct.unpack(f"<{G * E}f", smap["tgate.c"][1])
                for g in range(G):
                    gn = math.sqrt(sum(v * v for v in c_vals[g * E : (g + 1) * E]))
                    self.assertAlmostEqual(gn, 1.0, places=5)

    def test_from_gguf_roundtrip_and_combined_tgate_dir_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            E = 16
            hc = 4
            hn = hc * E
            G = 3
            distinct_mu = b"".join(
                struct.pack(f"<{hn}f", *[(g + 1) * 5.0 + i * 0.05 for i in range(hn)])
                for g in range(G)
            )
            distinct_c = b"".join(
                struct.pack(f"<{hn}f", *[3.0 if i == g else 0.0 for i in range(hn)])
                for g in range(G)
            )
            combined_dir_10 = b"".join(
                struct.pack(f"<{hn}f", *[(g + 1) * 0.25 for _ in range(hn)])
                for g in range(G)
            )
            gguf_p = tmp / "v3_qfn.gguf"
            json_p = tmp / "v3_qfn.json"
            _make_v3_gguf(
                gguf_p,
                [
                    ("router.mu", (E, hc), struct.pack(f"<{hn}f", *[0.1] * hn)),
                    ("router.w", (E, 2 * hc), struct.pack(f"<{2 * hn}f", *[0.2] * (2 * hn))),
                    ("router.ood_whiten", (E, hc), struct.pack(f"<{hn}f", *[1.5] * hn)),
                    ("direction.10", (E, 2 * hc), struct.pack(f"<{2 * hn}f", *[0.3] * (2 * hn))),
                    ("tgate.mu", (E, G * hc), distinct_mu),
                    ("tgate.c", (E, G * hc), distinct_c),
                    ("tgate.dir.10", (E, G * hc), combined_dir_10),
                ],
                arch_hint="inkling2",
                per_stream=1,
            )
            json_p.write_text(
                json.dumps(
                    {
                        "mode": "cast",
                        "description": "OpenCAST v1.0 test vector",
                        "scale": 1.0,
                        "layer_range": [10, 10],
                        "cast": {
                            "router_layer": 10,
                            "n_routes": 2,
                            "n_experts": 2,
                            "think_after": 128,
                            "router_bias": [0.0, 0.0],
                            "route_map": [[-1, 0, 0], [-1, 1, 1]],
                            "route_names": ["r0", "r1"],
                        },
                        "token_gates": {
                            "scale": 1.0,
                            "layer_range": [10, 10],
                            "gates": [
                                {"name": "g0", "gate_layer": 10, "layer_range": [10, 10], "tau_lo": 0.1, "tau_hi": 0.3},
                                {"name": "g1", "gate_layer": 9, "layer_range": [10, 10], "tau_lo": 0.1, "tau_hi": 0.3},
                                {"name": "g2", "gate_layer": 8, "layer_range": [10, 10], "tau_lo": 0.1, "tau_hi": 0.3},
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            out_oc = tmp / "v4_qfn.ocast"
            out_sh = tmp / "v4_qfn.shim.gguf"
            rc = ocast_cli.main(
                ["from-gguf", str(gguf_p), "-o", str(out_oc), "--emit-shim", str(out_sh)]
            )
            self.assertEqual(rc, 0)
            parsed = ocast_cli.parse_ocast_file(out_oc)
            self.assertEqual(parsed.errors, [])
            self.assertEqual(parsed.policy["arch_hint"], "inkling2")
            self.assertEqual(parsed.policy["hc"], 4)
            self.assertNotIn("opencast", json.dumps(parsed.policy).lower())
            self.assertEqual(parsed.policy["token_gates"]["gate_layer"], 8)
            tmap = {t.name: t for t in parsed.tensors}
            self.assertEqual(tmap["tgate.mu"].dims, (G, hc, E))
            self.assertIn("router.ood_inv_std", tmap)
            for g in range(G):
                self.assertEqual(tmap[f"tgate.dir.g{g}.10"].dims, (hc, E))

            skvs, sts = ocast_cli._parse_gguf_file(out_sh)
            smap = {nm: (ne, raw) for nm, ne, raw in sts}
            self.assertEqual(skvs["controlvector.model_hint"], "inkling2")
            self.assertEqual(smap["tgate.mu"][0], (E, G * hc))
            self.assertEqual(smap["tgate.mu"][1], distinct_mu)

    def test_shared_tgate_mu_broadcast_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            E = 16
            hc = 4
            G = 2
            shared_mu = struct.pack(f"<{hc * E}f", *[0.77] * (hc * E))
            pol = {
                "mode": "cast",
                "arch_hint": "qwen4exp",
                "hc": hc,
                "scale": 1.0,
                "layer_range": [10, 10],
                "cast": {
                    "router_layer": 10,
                    "n_routes": 1,
                    "n_experts": 1,
                    "router_bias": [0.0],
                    "route_map": [[-1, 0, 0]],
                    "route_names": ["r0"],
                },
                "token_gates": {
                    "scale": 1.0,
                    "layer_range": [10, 10],
                    "gates": [
                        {"name": "g0", "gate_layer": 10, "layer_range": [10, 10], "tau_lo": 0.1, "tau_hi": 0.3},
                        {"name": "g1", "gate_layer": 10, "layer_range": [10, 10], "tau_lo": 0.1, "tau_hi": 0.3},
                    ],
                },
            }
            ts = {
                "router.mu": ((hc, E), shared_mu),
                "router.w": ((1, hc, E), shared_mu),
                "direction.10": ((1, hc, E), shared_mu),
                "tgate.mu": ((hc, E), shared_mu),
                "tgate.c": ((G, hc, E), struct.pack(f"<{G * hc * E}f", *[1.0 / math.sqrt(hc * E)] * (G * hc * E))),
            }
            oc_p = tmp / "shared.ocast"
            sh_p = tmp / "shared.shim.gguf"
            ocast_cli._write_ocast_container(oc_p, pol, ts)
            self.assertEqual(ocast_cli.main(["emit-shim", str(oc_p), "-o", str(sh_p)]), 0)
            _, sts = ocast_cli._parse_gguf_file(sh_p)
            smap = {nm: (ne, raw) for nm, ne, raw in sts}
            self.assertEqual(smap["tgate.mu"][0], (E, hc * G))
            self.assertEqual(smap["tgate.mu"][1], shared_mu * G)

    def test_v64_emit_shim_strips_extensions_and_injects_noop_pid_for_ema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            E = 16
            hc = 2
            hn = hc * E
            G = 2
            pol = {
                "mode": "cast",
                "arch_hint": "qwen4exp",
                "hc": hc,
                "scale": 1.0,
                "layer_range": [10, 10],
                "cast": {
                    "router_layer": 10,
                    "n_routes": 2,
                    "n_experts": 1,
                    "low_rank_rank": 2,
                    "router_bias": [0.0, 0.0],
                    "think_router_bias": [0.2, -0.2],
                    "route_map": [[0, 0, 0], [0, 0, 0]],
                    "route_names": ["r0", "r1"],
                    "expert_inject_mode": ["subspace_project"],
                    "expert_guard_suspend_mask": [["has_tools", "has_grammar"]],
                    "require_cond_latch": True,
                    "cond_mode": "or",
                    "ml_router": {
                        "enabled": True,
                        "d_proj": 4,
                        "d_hid": 8,
                        "soft_topk": 2,
                        "has_val_head": True,
                        "unstarve_hard_threshold": 0.55,
                    },
                },
                "token_gates": {
                    "scale": 1.0,
                    "cond_mode": "or",
                    "layer_range": [10, 10],
                    "gates": [
                        {
                            "name": "probe",
                            "gate_layer": 10,
                            "layer_range": [10, 10],
                            "tau_lo": 0.2,
                            "tau_hi": 0.4,
                            "cond_probe": True,
                            "inhibit": {"prose": 1.0},
                        },
                        {
                            "name": "prose",
                            "gate_layer": 10,
                            "layer_range": [10, 10],
                            "tau_lo": 0.2,
                            "tau_hi": 0.5,
                            "inject_mode": "subspace_project",
                            "require_cond_latch": True,
                            "ema_alpha": 0.4,
                            "hyst_tau_on": 0.6,
                            "hyst_tau_off": 0.3,
                            "guard_suspend_mask": ["has_grammar"],
                        },
                    ],
                },
            }
            ts = {
                "router.mu": ((hc, E), struct.pack(f"<{hn}f", *[0.1] * hn)),
                "router.w": ((2, hc, E), struct.pack(f"<{2 * hn}f", *[0.2] * (2 * hn))),
                "router.think_w": ((2, hc, E), struct.pack(f"<{2 * hn}f", *[0.3] * (2 * hn))),
                "router.mlp_p": ((4, hc, E), struct.pack(f"<{4 * hn}f", *[0.05] * (4 * hn))),
                "router.mlp_w1": ((8, 8), struct.pack("<64f", *[0.1] * 64)),
                "router.mlp_b1": ((8,), struct.pack("<8f", *[0.0] * 8)),
                "router.mlp_w2": ((2, 8), struct.pack("<16f", *[0.1] * 16)),
                "router.mlp_b2": ((2,), struct.pack("<2f", *[0.0] * 2)),
                "router.mlp_val_w": ((8,), struct.pack("<8f", *[0.2] * 8)),
                "lowrank.u.10": ((1, hc, 2, E), struct.pack(f"<{2 * hn}f", *[0.5] * (2 * hn))),
                "tgate.mu": ((G, hc, E), struct.pack(f"<{G * hn}f", *[0.1] * (G * hn))),
                "tgate.c": ((G, hc, E), struct.pack(f"<{G * hn}f", *[1.0 / math.sqrt(hn)] * (G * hn))),
                "tgate.dir.g0.10": ((hc, E), struct.pack(f"<{hn}f", *[0.2] * hn)),
                "tgate.dir.g1.10": ((hc, E), struct.pack(f"<{hn}f", *[0.3] * hn)),
                "tgate.dir2.g1.10": ((hc, E), struct.pack(f"<{hn}f", *[0.4] * hn)),
            }
            oc_p = tmp / "v64.ocast"
            sh_p = tmp / "v64.shim.gguf"
            ocast_cli._write_ocast_container(
                oc_p,
                pol,
                ts,
                version=2,
                flags=ocast_cli.OCAST_FLAG_V2_EXT | ocast_cli.OCAST_FLAG_V64_EXT | ocast_cli.OCAST_FLAG_V65_ML_ROUTER,
            )
            self.assertEqual(ocast_cli.main(["verify", str(oc_p)]), 0)
            self.assertEqual(ocast_cli.main(["emit-shim", str(oc_p), "-o", str(sh_p)]), 0)

            _, sts = ocast_cli._parse_gguf_file(sh_p)
            smap = {nm: (ne, raw) for nm, ne, raw in sts}
            self.assertIn("direction.10", smap)
            self.assertEqual(smap["direction.10"][0], (E, hc))
            self.assertNotIn("router.think_w", smap)
            self.assertNotIn("router.mlp_p", smap)
            self.assertNotIn("router.mlp_w1", smap)
            self.assertNotIn("tgate.dir2.g1.10", smap)

            shim_j = json.loads(sh_p.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(shim_j["cast"]["expert_inject_mode"], ["geodesic_cosine_clamp"])
            self.assertEqual(shim_j["cast"]["expert_target_cos"], [0.15])
            for stripped in ("think_router_bias", "require_cond_latch", "cond_mode", "expert_guard_suspend_mask", "ml_router"):
                self.assertNotIn(stripped, shim_j["cast"])
            g0, g1 = shim_j["token_gates"]["gates"]
            self.assertIn("pid", g0)
            self.assertEqual(g0["pid"]["i_max"], 1.0)
            self.assertEqual(g0["pid"]["ki"], 0.0)
            self.assertEqual(g1["inject_mode"], "geodesic_cosine_clamp")
            for gobj in (g0, g1):
                for gk in ("cond_probe", "require_cond_latch", "ema_alpha", "hyst_tau_on", "hyst_tau_off", "guard_suspend_mask", "inhibit"):
                    self.assertNotIn(gk, gobj)


if __name__ == "__main__":
    unittest.main()
