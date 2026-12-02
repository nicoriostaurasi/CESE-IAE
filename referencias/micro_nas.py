"""
micro_nas.py — Hardware-aware ESP32-S3 Micro-NAS & Successive Halving runner (Phase 2 Track 1).

Explores 5,000+ `Relu`-only (0 Clip LUT overhead) architectures composed of:
  - `qarep`:      QARepBlock (fuses to single dense 3x3 Conv + Relu, 0 Add nodes)
  - `dws`:        DWSBlock (DW 3x3 + PW 1x1, optional residual)
  - `bottleneck`: BottleneckBlock (1x1 reduce r=0.5 -> QARep 3x3 group=1 -> 1x1 expand)

Subject to ESP32-S3 & Phase 2 hard constraints:
  - `C_last <= 128` (compact FC head)
  - `n_conv_gemm <= 18` (low `.espdl` metadata overhead)
  - `group == 1` or `group == Cin == Cout` ONLY
  - `Relu` ONLY (`0 Clip` nodes)

Two-stage screening:
  1. Ultra-fast analytical screener (<0.3s for 6,000+ configs) matching `evaluar.py`
     MACs, peak activation RAM, and `espdl_model.json` `.espdl` byte prediction.
  2. Exact `screen_arch.screen_pytorch_module` (real ONNX export + `evaluar.py` checks)
     verification on the top Pareto candidates across two target frontiers:
       - Competition frontier: `RAM <= 32 KB`, `.espdl` in `[48, 85] KB`, `MACs` in `[1.8, 5.5] M`
       - Oro frontier:         `RAM <= 16 KB`, `.espdl <= 62 KB`, `MACs <= 1.95 M`

Saves verified top 14 candidates (8 Competition + 6 Oro) to `nas_candidates.json`, and
provides a Successive Halving runner (`--run-sh`) supporting both 1-epoch CPU `--dry-run`
and full Colab GPU execution (`60 ep -> top 5 @ 250-300 ep`).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from arch_blocks import build_blueprint
from evaluar import BASE_BYTES, BASE_MACS
from profile_espdl import ESPDL_MODEL_PATH, predict_espdl_bytes
from screen_arch import screen_pytorch_module
from train_exp import ROOT_DIR, SALIDAS_DIR, build_arg_parser, train_experiment

NAS_CANDIDATES_PATH = ROOT_DIR / "nas_candidates.json"
DEFAULT_TEACHER = ROOT_DIR / "baseline_resnet56.pth"


# ---------------------------------------------------------------------------
# Fast Analytical Pre-Screener (Matches Fused ONNX evaluar.py Metrics)
# ---------------------------------------------------------------------------

def analytical_screen(cfg: dict, espdl_spec: dict | None = None) -> dict:
    """Computes exact fused params, MACs, peak activation RAM, and predicted .espdl bytes
    for a Relu-only BlueprintNet cfg without invoking torch.onnx.export (~0.02 ms/config).
    """
    c_stem, s_stem = int(cfg["stem"][0]), int(cfg["stem"][1])
    h = 32
    w = 32

    weight_elems = 0
    bias_elems = 0
    macs = 0
    n_conv = 0
    n_add = 0

    def _conv(cin: int, cout: int, k: int, s: int, g: int, cur_h: int, cur_w: int, extra_live: int = 0) -> tuple[int, int, int]:
        nonlocal weight_elems, bias_elems, macs, n_conv
        in_bytes = cin * cur_h * cur_w
        nh = (cur_h + s - 1) // s
        nw = (cur_w + s - 1) // s
        out_bytes = cout * nh * nw
        w_e = cout * (cin // g) * k * k
        weight_elems += w_e
        bias_elems += cout
        macs += out_bytes * (cin // g) * k * k
        n_conv += 1
        peak = in_bytes + out_bytes + extra_live
        return nh, nw, peak

    peak_ram = 0
    # Stem (3x3 dense, fuses to single Conv+Relu)
    h, w, p = _conv(3, c_stem, 3, s_stem, 1, h, w)
    peak_ram = max(peak_ram, p)
    c = c_stem

    for stage in cfg["stages"]:
        btype, cout, n_blocks, stride = stage[0], int(stage[1]), int(stage[2]), int(stage[3])
        opts = stage[4] if len(stage) > 4 and isinstance(stage[4], dict) else {}
        for i in range(n_blocks):
            s = stride if i == 0 else 1
            if btype in ("qarep", "conv"):
                h, w, p = _conv(c, cout, 3, s, 1, h, w)
                peak_ram = max(peak_ram, p)
            elif btype == "dws":
                use_res = bool(opts.get("res", False)) and (c == cout) and (s == 1)
                res_live = (c * h * w) if use_res else 0
                # DW 3x3: while DW runs, if res, x is also alive as input (no extra buffer beyond x)
                nh, nw, p1 = _conv(c, c, 3, s, c, h, w, extra_live=0)
                # PW 1x1: if res, x stays alive alongside DW_out and PW_out
                nh, nw, p2 = _conv(c, cout, 1, 1, 1, nh, nw, extra_live=res_live)
                peak_ram = max(peak_ram, p1, p2)
                if use_res:
                    # Add node: x + pw_out -> add_out = 3 * C*H*W
                    peak_ram = max(peak_ram, 3 * cout * nh * nw)
                    n_add += 1
                h, w = nh, nw
            elif btype == "bottleneck":
                ratio = float(opts.get("ratio", 0.5))
                mid = max(8, int(round(cout * ratio)))
                use_res = bool(opts.get("res", True)) and (c == cout) and (s == 1)
                res_live = (c * h * w) if use_res else 0
                # c1: 1x1 reduce (cin -> mid)
                h1, w1, p1 = _conv(c, mid, 1, 1, 1, h, w, extra_live=0)
                # c2: 3x3 dense QARep (mid -> mid, stride=s), res x alive if use_res
                h2, w2, p2 = _conv(mid, mid, 3, s, 1, h1, w1, extra_live=res_live)
                # c3: 1x1 expand (mid -> cout), res x alive if use_res
                h3, w3, p3 = _conv(mid, cout, 1, 1, 1, h2, w2, extra_live=res_live)
                peak_ram = max(peak_ram, p1, p2, p3)
                if use_res:
                    peak_ram = max(peak_ram, 3 * cout * h3 * w3)
                    n_add += 1
                h, w = h3, w3
            else:
                raise ValueError(f"Unsupported block type: {btype}")
            c = cout

    if cfg.get("head"):
        head_c = int(cfg["head"])
        h, w, p = _conv(c, head_c, 1, 1, 1, h, w)
        peak_ram = max(peak_ram, p)
        c = head_c

    # GlobalAveragePool + Linear(c, 100)
    peak_ram = max(peak_ram, c * h * w + c, c + 100)
    weight_elems += c * 100
    bias_elems += 100
    macs += c * 100
    n_conv_gemm = n_conv + 1

    feats = {
        "weight_elems": weight_elems,
        "bias_elems": bias_elems,
        "n_conv_gemm": n_conv_gemm,
        "n_add": n_add,
        "n_clip": 0,
    }
    pred_bytes = predict_espdl_bytes(feats, espdl_spec)
    est_score = 0.5 * (pred_bytes / BASE_BYTES) + 0.5 * (macs / BASE_MACS)

    return {
        "c_last": c,
        "parametros": weight_elems + bias_elems,
        "n_conv_gemm": n_conv_gemm,
        "n_add": n_add,
        "pred_espdl_bytes": pred_bytes,
        "pred_espdl_kb": round(pred_bytes / 1024.0, 2),
        "pico_activaciones_bytes": peak_ram,
        "pico_activaciones_kb": round(peak_ram / 1024.0, 2),
        "macs": macs,
        "macs_m": round(macs / 1e6, 3),
        "est_score": round(est_score, 4),
    }


# ---------------------------------------------------------------------------
# Search Space Generation (6,000+ Unique Configs)
# ---------------------------------------------------------------------------

def generate_search_space(n_target: int = 6000, seed: int = 42) -> list[dict]:
    """Deterministically samples diverse Relu-only ESP32-S3 architectures spanning
    QARep, DWS, and Bottleneck(r=0.5, g=1) families with C_last <= 128 and <= 18 layers.
    """
    rng = random.Random(seed)
    seen: set[str] = set()
    configs: list[dict] = []

    stem_opts = [
        (12, 1, "qarep"),
        (16, 1, "qarep"),
        (20, 1, "qarep"),
        (24, 1, "qarep"),
        (12, 2, "qarep"),
        (16, 2, "qarep"),
        (20, 2, "qarep"),
        (24, 2, "qarep"),
        (32, 2, "qarep"),
    ]
    c1_opts = [16, 20, 24, 28, 32, 40, 48]
    c2_opts = [32, 40, 48, 56, 64, 72, 80, 96]
    c3_opts = [48, 56, 64, 72, 80, 96, 112, 128]
    c4_opts = [64, 80, 96, 112, 128]

    attempts = 0
    max_attempts = n_target * 25
    while len(configs) < n_target and attempts < max_attempts:
        attempts += 1
        stem = rng.choice(stem_opts)
        s_stem = stem[1]
        n_stages = rng.choice([3, 4])

        if s_stem == 1:
            # 32x32 -> downsampling schedule
            if n_stages == 3:
                strides = rng.choice([[2, 2, 2], [1, 2, 2], [2, 2, 1]])
            else:
                strides = rng.choice([[2, 1, 2, 2], [1, 2, 2, 2], [2, 2, 1, 2]])
        else:
            # Already 16x16 after stem
            if n_stages == 3:
                strides = rng.choice([[1, 2, 2], [2, 2, 1], [1, 2, 1]])
            else:
                strides = rng.choice([[1, 1, 2, 2], [1, 2, 1, 2], [1, 2, 2, 1]])

        # Pick monotonically non-decreasing channel widths <= 128
        if n_stages == 3:
            w1 = rng.choice(c1_opts)
            w2 = rng.choice([c for c in c2_opts if c >= w1])
            w3 = rng.choice([c for c in c3_opts if c >= w2])
            widths = [w1, w2, w3]
        else:
            w1 = rng.choice(c1_opts)
            w2 = rng.choice([c for c in c2_opts if c >= w1])
            w3 = rng.choice([c for c in c3_opts if c >= w2])
            w4 = rng.choice([c for c in c4_opts if c >= w3])
            widths = [w1, w2, w3, w4]

        stages = []
        est_layers = 2  # stem + fc
        valid_cfg = True
        for idx in range(n_stages):
            btype = rng.choice(["qarep", "dws", "dws", "bottleneck"])
            # First stage prefers qarep or dws; deeper stages mix dws/bottleneck/qarep
            if idx == 0:
                btype = rng.choice(["qarep", "qarep", "dws"])
            n_blk = rng.choice([1, 1, 2, 2, 3]) if btype != "bottleneck" else rng.choice([1, 2])
            layer_cost = 1 if btype == "qarep" else (2 if btype == "dws" else 3)
            if est_layers + n_blk * layer_cost > 18:
                n_blk = max(1, (18 - est_layers) // layer_cost)
            if est_layers + n_blk * layer_cost > 18:
                valid_cfg = False
                break
            est_layers += n_blk * layer_cost

            if btype == "dws":
                opts = {"qa_dw": True, "res": rng.choice([False, False, True])}
            elif btype == "bottleneck":
                opts = {"ratio": 0.5, "res": rng.choice([True, False])}
            else:
                opts = {}
            stages.append([btype, widths[idx], n_blk, strides[idx], opts])

        if not valid_cfg or est_layers > 18:
            continue

        head = None
        if widths[-1] <= 96 and est_layers + 1 <= 18 and rng.random() < 0.15:
            head = rng.choice([c for c in (96, 112, 128) if c > widths[-1]])

        cfg = {
            "stem": list(stem),
            "stages": stages,
            "head": head,
            "dropout": 0.0,
        }
        key = json.dumps(cfg, sort_keys=True)
        if key not in seen:
            seen.add(key)
            configs.append(cfg)

    return configs


def _family_tag(cfg: dict) -> str:
    types = sorted({st[0] for st in cfg["stages"]})
    s_stem = cfg["stem"][1]
    return f"s{s_stem}_" + "+".join(types)


def _select_diverse_frontier(
    pool: list[tuple[dict, dict]],
    n_select: int,
    score_bins: list[tuple[float, float]],
    prefer_high_capacity: bool = True,
) -> list[tuple[dict, dict]]:
    """Selects diverse, high-capacity architectures distributed across score/size bins."""
    selected: list[tuple[dict, dict]] = []
    used_keys: set[str] = set()

    def _capacity_key(item: tuple[dict, dict]) -> tuple:
        cfg, m = item
        # Favor rich representational capacity (depth 11-16, wide last stage, balanced MACs & params)
        # while avoiding ultra-shallow degenerate topologies
        depth_bonus = 1.0 if 10 <= m["n_conv_gemm"] <= 16 else 0.7
        if prefer_high_capacity:
            return (
                depth_bonus * (m["c_last"] / 128.0) * (m["parametros"] / 1e4) * ((m["macs_m"] + 0.5) ** 0.5),
                -m["est_score"],
            )
        return (-m["est_score"], m["parametros"])

    per_bin = max(1, (n_select + len(score_bins) - 1) // len(score_bins))
    for lo, hi in score_bins:
        in_bin = [it for it in pool if lo <= it[1]["est_score"] < hi]
        in_bin.sort(key=_capacity_key, reverse=True)
        fam_counts: dict[str, int] = {}
        picked_bin = 0
        for cfg, m in in_bin:
            if len(selected) >= n_select or picked_bin >= per_bin:
                break
            k = json.dumps(cfg, sort_keys=True)
            if k in used_keys:
                continue
            fam = _family_tag(cfg)
            if fam_counts.get(fam, 0) >= 2:
                continue
            used_keys.add(k)
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
            selected.append((cfg, m))
            picked_bin += 1

    # Fill any remaining slots with best overall remaining candidates
    if len(selected) < n_select:
        rest = [it for it in pool if json.dumps(it[0], sort_keys=True) not in used_keys]
        rest.sort(key=_capacity_key, reverse=True)
        for cfg, m in rest:
            if len(selected) >= n_select:
                break
            selected.append((cfg, m))
            used_keys.add(json.dumps(cfg, sort_keys=True))

    return selected


def run_micro_nas_screening(
    n_samples: int = 6000,
    n_comp: int = 8,
    n_oro: int = 6,
    seed: int = 42,
    out_path: Path = NAS_CANDIDATES_PATH,
) -> dict:
    """Screens n_samples configs analytically and verifies top Competition & Oro frontiers via ONNX screen_arch.py."""
    t0 = time.perf_counter()
    espdl_spec = json.loads(ESPDL_MODEL_PATH.read_text()) if ESPDL_MODEL_PATH.exists() else None
    configs = generate_search_space(n_target=n_samples, seed=seed)

    comp_pool: list[tuple[dict, dict]] = []
    oro_pool: list[tuple[dict, dict]] = []

    for cfg in configs:
        m = analytical_screen(cfg, espdl_spec)
        if m["c_last"] > 128 or m["n_conv_gemm"] > 18:
            continue
        # Competition frontier: RAM <= 32 KB, .espdl in [48, 85] KB, MACs in [1.8, 5.5] M
        if (
            m["pico_activaciones_bytes"] <= 32768
            and 48.0 <= m["pred_espdl_kb"] <= 85.0
            and 1.8 <= m["macs_m"] <= 5.5
        ):
            comp_pool.append((cfg, m))
        # Oro frontier: RAM <= 16 KB, .espdl <= 62 KB, MACs <= 1.95 M (and meaningful capacity >= 28k params)
        if (
            m["pico_activaciones_bytes"] <= 16384
            and m["pred_espdl_kb"] <= 62.0
            and m["macs_m"] <= 1.95
            and m["parametros"] >= 28000
        ):
            oro_pool.append((cfg, m))

    t_analytic = time.perf_counter() - t0
    print(
        f"[Micro-NAS] Screened {len(configs):,} unique configs in {t_analytic:.2f}s "
        f"| Competition feasible: {len(comp_pool):,} | Oro feasible: {len(oro_pool):,}",
        flush=True,
    )

    # Select exact target count evenly stratified across all score/capacity bins
    comp_pre = _select_diverse_frontier(
        comp_pool,
        n_select=n_comp,
        score_bins=[(0.034, 0.043), (0.043, 0.051), (0.051, 0.058), (0.058, 0.072)],
    )
    oro_pre = _select_diverse_frontier(
        oro_pool,
        n_select=n_oro,
        score_bins=[(0.028, 0.033), (0.033, 0.037), (0.037, 0.043)],
    )
    comp_pre.sort(key=lambda it: it[1]["est_score"])
    oro_pre.sort(key=lambda it: it[1]["est_score"])

    # Exact ONNX verification via screen_arch.screen_pytorch_module
    def _verify_pool(items: list[tuple[dict, dict]], prefix: str, limit: int, ram_max: int, kb_lo: float, kb_hi: float, mac_lo: float, mac_hi: float) -> list[dict]:
        verified = []
        for cfg, m_ana in items:
            if len(verified) >= limit:
                break
            name = f"{prefix}-{len(verified) + 1:02d}"
            net, _ = build_blueprint(cfg, act_type="relu")
            r = screen_pytorch_module(net, name=name, espdl_spec=espdl_spec)
            if not r["valid"]:
                continue
            if not (
                r["pico_activaciones_bytes"] <= ram_max
                and kb_lo <= r["pred_espdl_kb"] <= kb_hi
                and mac_lo <= r["macs_m"] <= mac_hi
                and r["n_conv_gemm"] <= 18
            ):
                continue
            verified.append(
                {
                    "name": name,
                    "frontier": "competition" if prefix == "NAS-Comp" else "oro",
                    "family": _family_tag(cfg),
                    "cfg": cfg,
                    "screen": r,
                    "analytical_delta_macs": abs(r["macs"] - m_ana["macs"]),
                    "analytical_delta_ram": abs(r["pico_activaciones_bytes"] - m_ana["pico_activaciones_bytes"]),
                }
            )
        return verified

    comp_verified = _verify_pool(comp_pre, "NAS-Comp", n_comp, 32768, 48.0, 85.0, 1.8, 5.5)
    oro_verified = _verify_pool(oro_pre, "NAS-Oro", n_oro, 16384, 30.0, 62.0, 0.8, 1.95)

    total_sec = time.perf_counter() - t0
    payload = {
        "seed": seed,
        "total_screened": len(configs),
        "competition_feasible": len(comp_pool),
        "oro_feasible": len(oro_pool),
        "elapsed_sec": round(total_sec, 2),
        "competition": comp_verified,
        "oro": oro_verified,
    }
    out_path.write_text(json.dumps(payload, indent=2))

    print(f"\n=== Verified Micro-NAS Competition Frontier ({len(comp_verified)} candidates) ===")
    print(f"{'Name':<12} {'Family':<22} {'Params':>8} {'Layers':>6} {'Add':>3} {'Pred KB':>8} {'RAM KB':>7} {'MACs M':>7} {'Score':>7} {'Tiers'}")
    print("-" * 98)
    for it in comp_verified:
        s = it["screen"]
        print(
            f"{it['name']:<12} {it['family']:<22} {s['parametros']:>8,} {s['n_conv_gemm']:>6} {s['n_add']:>3} "
            f"{s['pred_espdl_kb']:>8.2f} {s['pico_activaciones_kb']:>7.2f} {s['macs_m']:>7.3f} {s['est_score']:>7.4f} {','.join(s['tiers_structural'])}"
        )

    print(f"\n=== Verified Micro-NAS Oro Frontier ({len(oro_verified)} candidates) ===")
    print(f"{'Name':<12} {'Family':<22} {'Params':>8} {'Layers':>6} {'Add':>3} {'Pred KB':>8} {'RAM KB':>7} {'MACs M':>7} {'Score':>7} {'Tiers'}")
    print("-" * 98)
    for it in oro_verified:
        s = it["screen"]
        print(
            f"{it['name']:<12} {it['family']:<22} {s['parametros']:>8,} {s['n_conv_gemm']:>6} {s['n_add']:>3} "
            f"{s['pred_espdl_kb']:>8.2f} {s['pico_activaciones_kb']:>7.2f} {s['macs_m']:>7.3f} {s['est_score']:>7.4f} {','.join(s['tiers_structural'])}"
        )

    print(f"\n[Micro-NAS] Saved {len(comp_verified) + len(oro_verified)} ONNX-verified candidates to {out_path} ({total_sec:.1f}s)")
    return payload


# ---------------------------------------------------------------------------
# Successive Halving Runner (Round 1: 60 ep -> Round 2: Top K @ 250-300 ep)
# ---------------------------------------------------------------------------

def run_successive_halving(
    nas_path: Path,
    salidas: Path,
    teacher: Path,
    round1_epochs: int = 60,
    round2_epochs: int = 260,
    top_comp: int = 3,
    top_oro: int = 2,
    kd_mode: str = "logit_std",
    bs: int = 128,
    seed: int = 42,
    device: str | None = None,
    dry_run: bool = False,
    skip_eval: bool = False,
    skip_existing: bool = False,
    no_csv: bool = False,
) -> dict:
    data = json.loads(nas_path.read_text())
    comp_list = data["competition"]
    oro_list = data["oro"]

    if dry_run:
        comp_list = comp_list[:1]
        oro_list = oro_list[:1]
        round1_epochs = 1
        round2_epochs = 1
        top_comp = 1
        top_oro = 1
        max_train = 256
        n_val_eval = 256
        phase_tag = "P2-NAS-dryrun"
    else:
        max_train = None
        n_val_eval = 4488
        phase_tag = "P2-NAS"

    salidas.mkdir(parents=True, exist_ok=True)
    try:
        import esp_ppq  # noqa: F401
        can_eval = not skip_eval
    except ImportError:
        can_eval = False

    def _train_candidate(item: dict, epochs: int, tag: str, do_eval: bool) -> dict:
        name = item["name"]
        exp_name = f"{name}_{tag}"
        alpha = 0.7 if item["frontier"] == "competition" else 0.5
        wd = 5e-4 if item["frontier"] == "competition" else 3e-4
        onnx_p = salidas / f"{exp_name}.onnx"
        log_p = salidas / f"{exp_name}.log.json"
        if skip_existing and onnx_p.exists() and log_p.exists():
            prev = json.loads(log_p.read_text())
            print(f"[RESUME] {exp_name} already completed (best_val_fp32={prev.get('best_val_fp32', 0):.4f})")
            return {"name": name, "exp_name": exp_name, "best_val_fp32": prev.get("best_val_fp32", 0.0), "onnx_path": str(onnx_p)}

        parser = build_arg_parser()
        cli = [
            name,
            "--act", "relu",
            "--epocas", str(epochs),
            "--warmup-epochs", str(min(5, max(1, epochs // 10))),
            "--lr", "0.1",
            "--wd", str(wd),
            "--wd-dw", "0.0",
            "--bs", str(bs),
            "--ema-decay", "0.999",
            "--cutout", "8",
            "--randaug", "0.15",
            "--teacher", str(teacher),
            "--kd-mode", kd_mode,
            "--alpha", str(alpha),
            "--T", "4.0",
            "--seed", str(seed),
            "--eval-every", str(1 if dry_run else 5),
            "--nombre", exp_name,
            "--salidas", str(salidas),
            "--phase", phase_tag,
            "--notes", f"Micro-NAS {tag} ({item['frontier']}, {item['family']})",
            "--n-val-eval", str(n_val_eval),
        ]
        if device:
            cli.extend(["--device", device])
        if max_train is not None:
            cli.extend(["--max-train-samples", str(max_train)])
        if do_eval and can_eval:
            cli.append("--eval-val")
        if no_csv:
            cli.append("--no-csv")

        res = train_experiment(parser.parse_args(cli))
        return {
            "name": name,
            "exp_name": exp_name,
            "frontier": item["frontier"],
            "best_val_fp32": res["best_val_fp32"],
            "onnx_path": str(res["onnx_path"]),
            "eval_val": res.get("eval_val"),
        }

    print(f"\n=== Micro-NAS Successive Halving Round 1 ({len(comp_list)} Comp + {len(oro_list)} Oro @ {round1_epochs} ep) ===")
    r1_comp = [_train_candidate(it, round1_epochs, f"r1_{round1_epochs}ep", do_eval=False) for it in comp_list]
    r1_oro = [_train_candidate(it, round1_epochs, f"r1_{round1_epochs}ep", do_eval=False) for it in oro_list]

    r1_comp.sort(key=lambda x: x["best_val_fp32"], reverse=True)
    r1_oro.sort(key=lambda x: x["best_val_fp32"], reverse=True)

    promoted_comp_names = {x["name"] for x in r1_comp[:top_comp]}
    promoted_oro_names = {x["name"] for x in r1_oro[:top_oro]}
    promoted = [it for it in comp_list if it["name"] in promoted_comp_names] + [
        it for it in oro_list if it["name"] in promoted_oro_names
    ]

    print(f"\n=== Micro-NAS Successive Halving Round 2 ({len(promoted)} promoted @ {round2_epochs} ep) ===")
    r2_results = [_train_candidate(it, round2_epochs, f"r2_{round2_epochs}ep", do_eval=True) for it in promoted]

    sh_summary = {
        "round1_epochs": round1_epochs,
        "round2_epochs": round2_epochs,
        "round1_comp": r1_comp,
        "round1_oro": r1_oro,
        "round2": r2_results,
    }
    (salidas / "nas_sh_summary.json").write_text(json.dumps(sh_summary, indent=2, default=str))
    return sh_summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-samples", type=int, default=6000, help="Number of unique configs to screen analytically")
    ap.add_argument("--n-comp", type=int, default=8, help="Number of Competition frontier candidates to select")
    ap.add_argument("--n-oro", type=int, default=6, help="Number of Oro frontier candidates to select")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=NAS_CANDIDATES_PATH)
    ap.add_argument("--run-sh", action="store_true", help="Run Successive Halving training on selected candidates")
    ap.add_argument("--dry-run", action="store_true", help="Fast 1-epoch CPU dry-run of Successive Halving")
    ap.add_argument("--round1-epochs", type=int, default=60)
    ap.add_argument("--round2-epochs", type=int, default=260)
    ap.add_argument("--top-comp", type=int, default=3)
    ap.add_argument("--top-oro", type=int, default=2)
    ap.add_argument("--kd-mode", default="logit_std", choices=["logit_std", "dkd", "hinton"])
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--device", default=None)
    ap.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    ap.add_argument("--salidas", type=Path, default=None)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-csv", action="store_true")
    args = ap.parse_args()

    if not args.out.exists() or not args.run_sh:
        run_micro_nas_screening(
            n_samples=args.n_samples,
            n_comp=args.n_comp,
            n_oro=args.n_oro,
            seed=args.seed,
            out_path=args.out,
        )

    if args.run_sh:
        salidas = args.salidas or (SALIDAS_DIR / ("phase2_nas_dryrun" if args.dry_run else "phase2_nas"))
        run_successive_halving(
            nas_path=args.out,
            salidas=salidas,
            teacher=args.teacher,
            round1_epochs=args.round1_epochs,
            round2_epochs=args.round2_epochs,
            top_comp=args.top_comp,
            top_oro=args.top_oro,
            kd_mode=args.kd_mode,
            bs=args.bs,
            seed=args.seed,
            device=args.device,
            dry_run=args.dry_run,
            skip_eval=args.skip_eval,
            skip_existing=args.skip_existing,
            no_csv=args.no_csv,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
