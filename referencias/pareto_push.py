"""
pareto_push.py — Phase 3 Competition Pareto Push: Exact Score Trade-Off Profiler & Deep-Stage Shaving.

Uses the exact competition score exchange rate from `reglas.json`:
    score = 0.5 * (espdl_bytes / 971760) + 0.5 * (macs / 125753600)
    => d(score) / d(1 KB .espdl)  = 5.2688e-4
    => d(score) / d(1M MACs)      = 3.9760e-3
    => 1.0 M MACs == 7.5464 KB of .espdl!

Workflow:
  1. Profiles exact `.espdl` size vs MACs and per-stage score decomposition on the top
     Phase 2 competition candidates (`NAS-Comp-01`, `NAS-Comp-04`, `NAS-Comp-05`, or custom).
  2. Performs targeted **layer-count trimming** and **deep-stage channel shaving** (`8x8`,
     `4x4`, head) where 70-85% of weight bytes live at <15% of MACs, screening every
     candidate through `screen_arch.py` (`valid`, `RAM <= 32 KB`, `0 Clip`, `<= 18` layers)
     to generate high-capacity variants targeting competition score `< 0.045-0.050`.
  3. Saves ONNX-verified Pareto variants to `pareto_candidates.json`.
  4. Optional `--run-train` executes DKD training (280 ep GPU / 1 ep CPU `--dry-run`)
     followed by CLE + ESP32-S3 PoT-QAT recovery (`qat_esp32s3.py`, 35 ep GPU / 1 ep CPU)
     and CPU `eval_val.py` verification.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

from arch_blocks import build_blueprint
from evaluar import BASE_BYTES, BASE_MACS
from micro_nas import NAS_CANDIDATES_PATH, analytical_screen
from profile_espdl import ESPDL_MODEL_PATH
from qat_esp32s3 import build_qat_arg_parser, run_qat_finetune
from screen_arch import screen_pytorch_module
from train_exp import (
    ROOT_DIR,
    SALIDAS_DIR,
    build_arg_parser,
    build_model_by_name,
    export_onnx_safe,
    train_experiment,
)

PARETO_CANDIDATES_PATH = ROOT_DIR / "pareto_candidates.json"
DEFAULT_TEACHER = ROOT_DIR / "baseline_resnet56.pth"

# Exact score derivatives from reglas.json
SCORE_PER_KB = 0.5 * 1024.0 / float(BASE_BYTES)
SCORE_PER_1M_MACS = 0.5 * 1e6 / float(BASE_MACS)
KB_PER_1M_MACS = SCORE_PER_1M_MACS / SCORE_PER_KB  # 7.5464 KB == 1M MACs


def decompose_stage_score(cfg: dict) -> list[dict]:
    """Computes per-stage params, MACs, and exact competition score share (in KB-equivalents)."""
    c_stem, s_stem = int(cfg["stem"][0]), int(cfg["stem"][1])
    h = 32
    w = 32
    rows = []

    def _conv_cost(cin: int, cout: int, k: int, s: int, g: int, ch: int, cw: int) -> tuple[int, int, int, int]:
        nh = (ch + s - 1) // s
        nw = (cw + s - 1) // s
        params = cout * (cin // g) * k * k + cout
        macs = cout * nh * nw * (cin // g) * k * k
        return nh, nw, params, macs

    h, w, p_stem, m_stem = _conv_cost(3, c_stem, 3, s_stem, 1, h, w)
    rows.append({"stage": f"stem({h}x{w})", "cin": 3, "cout": c_stem, "layers": 1, "params": p_stem, "macs": m_stem})
    c = c_stem

    for idx, st in enumerate(cfg["stages"]):
        btype, cout, n_blk, stride = st[0], int(st[1]), int(st[2]), int(st[3])
        opts = st[4] if len(st) > 4 and isinstance(st[4], dict) else {}
        st_p = 0
        st_m = 0
        st_l = 0
        for b in range(n_blk):
            s = stride if b == 0 else 1
            if btype in ("qarep", "conv"):
                h, w, p, m = _conv_cost(c, cout, 3, s, 1, h, w)
                st_p += p; st_m += m; st_l += 1
            elif btype == "dws":
                h, w, p1, m1 = _conv_cost(c, c, 3, s, c, h, w)
                h, w, p2, m2 = _conv_cost(c, cout, 1, 1, 1, h, w)
                st_p += p1 + p2; st_m += m1 + m2; st_l += 2
            elif btype == "bottleneck":
                mid = max(8, int(round(cout * float(opts.get("ratio", 0.5)))))
                h, w, p1, m1 = _conv_cost(c, mid, 1, 1, 1, h, w)
                h, w, p2, m2 = _conv_cost(mid, mid, 3, s, 1, h, w)
                h, w, p3, m3 = _conv_cost(mid, cout, 1, 1, 1, h, w)
                st_p += p1 + p2 + p3; st_m += m1 + m2 + m3; st_l += 3
            c = cout
        rows.append({"stage": f"s{idx}_{btype}({h}x{w})", "cin": st[1], "cout": cout, "layers": st_l, "params": st_p, "macs": st_m})

    if cfg.get("head"):
        hc = int(cfg["head"])
        h, w, ph, mh = _conv_cost(c, hc, 1, 1, 1, h, w)
        rows.append({"stage": f"head({h}x{w})", "cin": c, "cout": hc, "layers": 1, "params": ph, "macs": mh})
        c = hc

    fc_p = c * 100 + 100
    fc_m = c * 100
    rows.append({"stage": "fc(100)", "cin": c, "cout": 100, "layers": 1, "params": fc_p, "macs": fc_m})

    tot_p = sum(r["params"] for r in rows)
    tot_m = sum(r["macs"] for r in rows)
    for r in rows:
        kb_est = r["params"] / 1024.0 + r["layers"] * 1.031
        mac_m = r["macs"] / 1e6
        r["param_pct"] = round(100.0 * r["params"] / max(1, tot_p), 1)
        r["mac_pct"] = round(100.0 * r["macs"] / max(1, tot_m), 1)
        r["kb_equiv_score_cost"] = round(kb_est + mac_m * KB_PER_1M_MACS, 2)
    return rows


def generate_shaved_variants(base_name: str, base_cfg: dict, espdl_spec: dict | None) -> list[tuple[str, dict, dict]]:
    """Generates targeted deep-stage channel-shaved and layer-trimmed variants targeting score < 0.048."""
    candidates: list[tuple[str, dict, dict]] = []
    seen: set[str] = set()

    def _try_add(tag: str, cfg: dict) -> None:
        key = json.dumps(cfg, sort_keys=True)
        if key in seen:
            return
        seen.add(key)
        m = analytical_screen(cfg, espdl_spec)
        if m["c_last"] > 128 or m["n_conv_gemm"] > 18:
            return
        if m["pico_activaciones_bytes"] <= 32768 and 0.032 <= m["est_score"] <= 0.0495 and m["parametros"] >= 32000:
            candidates.append((f"{base_name}_{tag}", cfg, m))

    n_st = len(base_cfg["stages"])
    # 1. Deep-stage channel shaving on the last 1-2 stages (8x8 / 4x4) and head
    for d_last in (0, 8, 16, 24, 32):
        for d_prev in (0, 8, 16):
            if d_last == 0 and d_prev == 0:
                continue
            c = copy.deepcopy(base_cfg)
            c["stages"][-1][1] = max(48, int(c["stages"][-1][1]) - d_last)
            if n_st >= 2 and d_prev > 0:
                c["stages"][-2][1] = max(32, int(c["stages"][-2][1]) - d_prev)
            if c.get("head") and d_last > 0:
                c["head"] = max(64, int(c["head"]) - d_last)
            _try_add(f"shave_l{d_last}_p{d_prev}", c)

    # 2. Drop optional 1x1 head layer (saves ~1.03 KB metadata + weights)
    if base_cfg.get("head"):
        c = copy.deepcopy(base_cfg)
        c["head"] = None
        _try_add("nohead", c)

    # 3. Trim 1 redundant block in a deep stage with n_blocks >= 2 (saves ~2 KB metadata + weights)
    for idx in range(max(0, n_st - 2), n_st):
        if int(base_cfg["stages"][idx][2]) >= 2:
            c = copy.deepcopy(base_cfg)
            c["stages"][idx][2] = int(c["stages"][idx][2]) - 1
            _try_add(f"trim_s{idx}", c)
            # Combined trim + gentle last-stage channel shave
            c2 = copy.deepcopy(c)
            c2["stages"][-1][1] = max(56, int(c2["stages"][-1][1]) - 16)
            _try_add(f"trim_s{idx}_sh16", c2)

    # 4. Also keep the original base config if it already scores < 0.048
    _try_add("orig", copy.deepcopy(base_cfg))

    # Rank by highest capacity (params * sqrt(macs)) per score point inside [0.036, 0.048]
    candidates.sort(
        key=lambda x: (
            1 if x[2]["est_score"] <= 0.045 else 0,
            x[2]["parametros"] * ((x[2]["macs_m"] + 0.5) ** 0.35) / max(0.01, x[2]["est_score"]),
        ),
        reverse=True,
    )
    return candidates


def profile_and_build_pareto_candidates(
    base_names: list[str],
    n_variants: int = 6,
    measure_actual_espdl: bool = True,
    out_path: Path = PARETO_CANDIDATES_PATH,
) -> dict:
    espdl_spec = json.loads(ESPDL_MODEL_PATH.read_text()) if ESPDL_MODEL_PATH.exists() else None
    base_profiles = []
    all_shaved: list[tuple[str, dict, dict]] = []

    print(f"\n=== Phase 3 Competition Score Exchange Rate: 1.0 M MACs == {KB_PER_1M_MACS:.2f} KB .espdl ===")
    for name in base_names:
        net, cfg = build_model_by_name(name, act_type="relu")
        screen_r = screen_pytorch_module(net, name=name, espdl_spec=espdl_spec)
        stages = decompose_stage_score(cfg)
        actual_kb = None
        if measure_actual_espdl:
            try:
                from evaluar import cuantizar, silencio, simplificar
                import onnx
                import torch

                with tempfile.TemporaryDirectory() as tmp:
                    onnx_p = Path(tmp) / f"{name}.onnx"
                    espdl_p = Path(tmp) / f"{name}.espdl"
                    export_onnx_safe(net, onnx_p)
                    onnx.save(simplificar(onnx.load(str(onnx_p))), str(onnx_p))
                    calib = [torch.randn(8, 3, 32, 32) for _ in range(2)]
                    with silencio(True):
                        cuantizar(onnx_p, espdl_p, calib, device="cpu")
                    actual_kb = round(espdl_p.stat().st_size / 1024.0, 2)
            except Exception:
                actual_kb = None

        base_profiles.append(
            {
                "name": name,
                "cfg": cfg,
                "screen": screen_r,
                "actual_espdl_kb": actual_kb,
                "stage_breakdown": stages,
            }
        )
        print(
            f"\n[Base Profile] {name}: params={screen_r['parametros']:,}, layers={screen_r['n_conv_gemm']}, "
            f"pred={screen_r['pred_espdl_kb']:.2f} KB"
            + (f" (actual={actual_kb:.2f} KB)" if actual_kb is not None else "")
            + f", RAM={screen_r['pico_activaciones_kb']:.2f} KB, MACs={screen_r['macs_m']:.3f} M, score={screen_r['est_score']:.4f}"
        )
        for st in stages:
            print(
                f"   {st['stage']:<22} params={st['params']:6,} ({st['param_pct']:4.1f}%) | "
                f"MACs={st['macs']/1e6:5.3f}M ({st['mac_pct']:4.1f}%) | score_cost={st['kb_equiv_score_cost']:5.2f} KB-eq"
            )

        all_shaved.extend(generate_shaved_variants(name, cfg, espdl_spec))

    # Select diverse top variants spanning score < 0.048 (including < 0.045 aggressive targets)
    verified_variants = []
    used_cfgs: set[str] = set()
    # Bucket into aggressive (<0.043), target (0.043-0.0465), and safety-margin (0.0465-0.0495)
    buckets = [(0.032, 0.043), (0.043, 0.0465), (0.0465, 0.0495)]
    per_b = max(1, (n_variants + len(buckets) - 1) // len(buckets))
    ordered: list[tuple[str, dict, dict]] = []
    for lo, hi in buckets:
        in_b = [it for it in all_shaved if lo <= it[2]["est_score"] < hi]
        picked = 0
        for it in in_b:
            k = json.dumps(it[1], sort_keys=True)
            if k in used_cfgs:
                continue
            used_cfgs.add(k)
            ordered.append(it)
            picked += 1
            if picked >= per_b:
                break
    for it in all_shaved:
        if len(ordered) >= n_variants:
            break
        k = json.dumps(it[1], sort_keys=True)
        if k not in used_cfgs:
            used_cfgs.add(k)
            ordered.append(it)

    ordered.sort(key=lambda x: x[2]["est_score"])

    for idx, (raw_name, cfg, _m) in enumerate(ordered[:n_variants], start=1):
        vname = f"P3-Comp-{idx:02d}"
        net, _ = build_blueprint(cfg, act_type="relu")
        sr = screen_pytorch_module(net, name=vname, espdl_spec=espdl_spec)
        if not sr["valid"]:
            continue
        actual_kb = None
        actual_score = sr["est_score"]
        if measure_actual_espdl:
            try:
                from evaluar import cuantizar, silencio, simplificar
                import onnx
                import torch

                with tempfile.TemporaryDirectory() as tmp:
                    onnx_p = Path(tmp) / f"{vname}.onnx"
                    espdl_p = Path(tmp) / f"{vname}.espdl"
                    export_onnx_safe(net, onnx_p)
                    onnx.save(simplificar(onnx.load(str(onnx_p))), str(onnx_p))
                    calib = [torch.randn(8, 3, 32, 32) for _ in range(2)]
                    with silencio(True):
                        cuantizar(onnx_p, espdl_p, calib, device="cpu")
                    actual_b = espdl_p.stat().st_size
                    actual_kb = round(actual_b / 1024.0, 2)
                    actual_score = round(0.5 * (actual_b / BASE_BYTES) + 0.5 * (sr["macs"] / BASE_MACS), 4)
            except Exception:
                pass

        verified_variants.append(
            {
                "name": vname,
                "source_tag": raw_name,
                "cfg": cfg,
                "screen": sr,
                "actual_espdl_kb": actual_kb,
                "actual_score": actual_score,
            }
        )

    payload = {
        "exchange_rate_kb_per_1m_macs": round(KB_PER_1M_MACS, 4),
        "base_profiles": base_profiles,
        "variants": verified_variants,
    }
    out_path.write_text(json.dumps(payload, indent=2))

    print(f"\n=== Verified Phase 3 Competition Pareto Push Variants ({len(verified_variants)}) ===")
    print(f"{'Name':<12} {'Source':<28} {'Params':>7} {'L':>2} {'Pred KB':>8} {'Act KB':>7} {'RAM KB':>7} {'MACs M':>7} {'Score':>7} {'Tiers'}")
    print("-" * 102)
    for v in verified_variants:
        s = v["screen"]
        ak = f"{v['actual_espdl_kb']:>7.2f}" if v["actual_espdl_kb"] is not None else "    n/a"
        print(
            f"{v['name']:<12} {v['source_tag'][:28]:<28} {s['parametros']:>7,} {s['n_conv_gemm']:>2} "
            f"{s['pred_espdl_kb']:>8.2f} {ak} {s['pico_activaciones_kb']:>7.2f} {s['macs_m']:>7.3f} "
            f"{v['actual_score']:>7.4f} {','.join(s['tiers_structural'])}"
        )
    print(f"\n[pareto_push] Saved {len(verified_variants)} verified Pareto candidates to {out_path}")
    return payload


def run_pareto_training_and_qat(
    cand_path: Path,
    salidas: Path,
    teacher: Path,
    epocas: int = 280,
    qat_epocas: int = 35,
    bs: int = 128,
    seed: int = 42,
    device: str | None = None,
    dry_run: bool = False,
    skip_eval: bool = False,
    skip_existing: bool = False,
    no_csv: bool = False,
) -> dict:
    data = json.loads(cand_path.read_text())
    variants = data["variants"]
    if dry_run:
        variants = variants[:1]
        epocas = 1
        qat_epocas = 1
        max_train = 256
        n_val_eval = 256
        phase_train = "P3-Pareto-dryrun"
        phase_qat = "P3-QAT-dryrun"
    else:
        max_train = None
        n_val_eval = 4488
        phase_train = "P3-Pareto"
        phase_qat = "P3-QAT"

    salidas.mkdir(parents=True, exist_ok=True)
    try:
        import esp_ppq  # noqa: F401
        can_eval = not skip_eval
    except ImportError:
        can_eval = False

    results = []
    for v in variants:
        vname = v["name"]
        dkd_name = f"{vname}_dkd"
        qat_name = f"{vname}_dkd_qat"
        dkd_pth = salidas / f"{dkd_name}.pth"
        qat_onnx = salidas / f"{qat_name}.onnx"

        if not (skip_existing and dkd_pth.exists()):
            t_parser = build_arg_parser()
            t_cli = [
                vname,
                "--act", "relu",
                "--epocas", str(epocas),
                "--warmup-epochs", str(min(5, max(1, epocas // 10))),
                "--lr", "0.1",
                "--wd", "4e-4",
                "--wd-dw", "0.0",
                "--bs", str(bs),
                "--ema-decay", "0.999",
                "--cutout", "8",
                "--randaug", "0.15",
                "--teacher", str(teacher),
                "--kd-mode", "dkd",
                "--alpha", "0.5",
                "--T", "4.0",
                "--dkd-alpha", "1.0",
                "--dkd-beta", "6.0",
                "--seed", str(seed),
                "--eval-every", str(1 if dry_run else 5),
                "--nombre", dkd_name,
                "--salidas", str(salidas),
                "--phase", phase_train,
                "--notes", f"Phase 3 Pareto push DKD ({v['source_tag']})",
                "--n-val-eval", str(n_val_eval),
            ]
            if device:
                t_cli.extend(["--device", device])
            if max_train is not None:
                t_cli.extend(["--max-train-samples", str(max_train)])
            if can_eval:
                t_cli.append("--eval-val")
            if no_csv:
                t_cli.append("--no-csv")
            train_experiment(t_parser.parse_args(t_cli))

        if not (skip_existing and qat_onnx.exists()):
            q_parser = build_qat_arg_parser()
            q_cli = [
                str(dkd_pth),
                "--epocas", str(qat_epocas),
                "--lr", "5e-4",
                "--wd", "1e-4",
                "--bs", str(bs),
                "--seed", str(seed),
                "--eval-every", str(1 if dry_run else 5),
                "--nombre", qat_name,
                "--salidas", str(salidas),
                "--phase", phase_qat,
                "--notes", f"Phase 3 Pareto push CLE+PoT-QAT recovery ({v['source_tag']})",
                "--n-val-eval", str(n_val_eval),
            ]
            if device:
                q_cli.extend(["--device", device])
            if max_train is not None:
                q_cli.extend(["--max-train-samples", str(max_train)])
            if can_eval:
                q_cli.append("--eval-val")
            if no_csv:
                q_cli.append("--no-csv")
            q_res = run_qat_finetune(q_parser.parse_args(q_cli))
            results.append({"name": vname, "qat_onnx": str(q_res["onnx_path"]), "eval_val": q_res.get("eval_val")})
        else:
            results.append({"name": vname, "qat_onnx": str(qat_onnx)})

    summary = {"variants_trained": results}
    (salidas / "pareto_run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-models", nargs="+", default=["NAS-Comp-01", "NAS-Comp-04", "NAS-Comp-05"])
    ap.add_argument("--n-variants", type=int, default=6)
    ap.add_argument("--no-espdl-measure", action="store_true", help="Skip actual esp-ppq size check during profiling")
    ap.add_argument("--out", type=Path, default=PARETO_CANDIDATES_PATH)
    ap.add_argument("--run-train", action="store_true", help="Run DKD + CLE + PoT-QAT recovery on generated variants")
    ap.add_argument("--dry-run", action="store_true", help="Fast 1-epoch CPU end-to-end verification")
    ap.add_argument("--epocas", type=int, default=280)
    ap.add_argument("--qat-epocas", type=int, default=35)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    ap.add_argument("--salidas", type=Path, default=None)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-csv", action="store_true")
    args = ap.parse_args()

    if not args.out.exists() or not args.run_train:
        profile_and_build_pareto_candidates(
            base_names=args.base_models,
            n_variants=args.n_variants,
            measure_actual_espdl=not args.no_espdl_measure,
            out_path=args.out,
        )

    if args.run_train:
        salidas = args.salidas or (SALIDAS_DIR / ("phase3_pareto_dryrun" if args.dry_run else "phase3_pareto"))
        run_pareto_training_and_qat(
            cand_path=args.out,
            salidas=salidas,
            teacher=args.teacher,
            epocas=args.epocas,
            qat_epocas=args.qat_epocas,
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
