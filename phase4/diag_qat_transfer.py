"""Fast PTQ-0 isolation, esp-ppq SNR/scale-mismatch, and FakeQ/unwrap/ORT parity diagnostics.

Runs directly on a saved Drive RUN_DIR without re-training FP32, strictly using
val[:512] for calibration/SNR and val[512:] for evaluation (Rule 1).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for _p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import datos
import evaluar
from phase2.models import build_model_from_cfg, export_onnx_safe, fuse_model, load_student_checkpoint
from phase4.eval_val import evaluate_on_val, run_eval_val_subprocess
from phase4.quant_hardening import (
    PoTQuantConv2d,
    PoTQuantLinear,
    PoTQuantPool,
    PoTQuantResidualBlock,
    apply_cle_auto,
    calibrate_pot_qat,
    calibrate_pot_qat_esp_ppq,
    calibrate_pot_qat_kl,
    compute_pot_scale,
    weight_kurtosis,
    wrap_pot_qat,
)
from phase4.splits import N_CALIB, load_train_val_uint8
from phase4.trainer import atomic_write_text, evaluate_torch_acc


def _load_candidates(
    run_dir: Path, run_name: str, cfg_override: dict[str, Any] | None = None
) -> list[tuple[str, nn.Module, int | None]]:
    """Loads up to 3 FP32 sources from `run_dir`: best_ema, ckpt_ema, and ckpt_model."""
    candidates: list[tuple[str, nn.Module, int | None]] = []
    best_p = run_dir / f"{run_name}.best_ema_fp32.pth"
    if not best_p.is_file():
        best_p = run_dir / "best_fp32.pth"
    if best_p.is_file():
        m_best, ck_best = load_student_checkpoint(best_p)
        candidates.append(("best_ema", m_best, ck_best.get("best_epoch")))

    ckpt_p = run_dir / f"{run_name}.checkpoint.pth"
    if ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        cfg = cfg_override or ck.get("cfg")
        ep = ck.get("epoch")
        if cfg is not None:
            for key, label in (("ema_model", "ckpt_ema"), ("ema", "ckpt_ema"), ("model", "ckpt_model")):
                sd = ck.get(key)
                if sd is not None and not any(lbl == label for lbl, _, _ in candidates):
                    mod = build_model_from_cfg(cfg)
                    mod.load_state_dict(sd, strict=True)
                    candidates.append((label, mod, ep))

    if not candidates:
        raise FileNotFoundError(f"No FP32 checkpoints found in {run_dir} for {run_name!r}")
    return candidates


def _weight_stats(fused_model: nn.Module) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, mod in fused_model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            w = mod.weight.detach().float()
            rows.append(
                {
                    "layer": name,
                    "type": type(mod).__name__,
                    "abs_max": round(float(w.abs().max().item()), 6),
                    "kurtosis": round(float(weight_kurtosis(w).item()), 4),
                }
            )
    return rows


def _scale_mismatches(
    fused_model: nn.Module,
    x_calib: torch.Tensor,
    esp_json: Path,
) -> list[dict[str, Any]]:
    """Compares PyTorch abs_max and KL-4096 PoT scales against esp-ppq model.json scales."""
    m_abs = wrap_pot_qat(fused_model, quantize_aux_ops=True)
    calibrate_pot_qat(m_abs, x_calib)
    m_kl = wrap_pot_qat(fused_model, quantize_aux_ops=True)
    calibrate_pot_qat_kl(m_kl, x_calib)
    m_esp = wrap_pot_qat(fused_model, quantize_aux_ops=True)
    calibrate_pot_qat_esp_ppq(m_esp, x_calib, esp_ppq_json_path=esp_json)

    def _obs_scales(m: nn.Module) -> dict[str, float]:
        out: dict[str, float] = {}
        for name, mod in m.named_modules():
            if isinstance(mod, (PoTQuantConv2d, PoTQuantLinear)):
                out[name] = float(compute_pot_scale(mod.act_max).item())
                if isinstance(mod, PoTQuantLinear) and mod.out_q is not None:
                    out[f"{name}.out"] = float(compute_pot_scale(mod.out_q.act_max).item())
            elif isinstance(mod, PoTQuantPool):
                out[f"{name}.in"] = float(compute_pot_scale(mod.in_q.act_max).item())
                out[f"{name}.out"] = float(compute_pot_scale(mod.out_q.act_max).item())
            elif isinstance(mod, PoTQuantResidualBlock):
                out[f"{name}.main"] = float(compute_pot_scale(mod.main_q.act_max).item())
                out[f"{name}.skip"] = float(compute_pot_scale(mod.skip_q.act_max).item())
                out[f"{name}.out"] = float(compute_pot_scale(mod.out_q.act_max).item())
        return out

    s_abs, s_kl, s_esp = _obs_scales(m_abs), _obs_scales(m_kl), _obs_scales(m_esp)
    mismatches: list[dict[str, Any]] = []
    for k in sorted(s_abs):
        sa, sk, se = s_abs[k], s_kl.get(k, s_abs[k]), s_esp.get(k, s_kl.get(k, s_abs[k]))
        if abs(sa - se) > 1e-12 or abs(sk - se) > 1e-12:
            mismatches.append(
                {
                    "observer": k,
                    "scale_absmax": sa,
                    "scale_kl4096": sk,
                    "scale_esp_ppq": se,
                    "ratio_absmax_esp": round(sa / max(se, 1e-12), 4),
                    "ratio_kl_esp": round(sk / max(se, 1e-12), 4),
                }
            )
    return mismatches


def run_diag_qat_transfer(
    run_dir: Path | str,
    run_name: str,
    *,
    cfg: dict[str, Any] | None = None,
    out_dir: Path | str | None = None,
    n_val: int | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Runs PTQ-0 isolation matrix, esp-ppq SNR + scale mismatch analysis, and export parity checks."""
    emit = log or (lambda msg: print(msg, flush=True))
    run_dir = Path(run_dir)
    diag_dir = Path(out_dir) if out_dir is not None else (run_dir / "diag_transfer")
    cand_dir = diag_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    sp = load_train_val_uint8()
    x_val_u8, y_val_all = sp["val"]
    x_calib = datos.normalizar(x_val_u8[:N_CALIB])
    n_eval = int(n_val) if n_val is not None else len(x_val_u8) - N_CALIB
    xv_eval = datos.normalizar(x_val_u8[N_CALIB : N_CALIB + n_eval])
    yv_eval = y_val_all[N_CALIB : N_CALIB + n_eval]

    sources = _load_candidates(run_dir, run_name, cfg_override=cfg)
    ptq0_rows: list[dict[str, Any]] = []
    built_models: dict[str, tuple[nn.Module, Path, Path]] = {}

    for src_name, raw_mod, ep in sources:
        fused, fuse_diff = fuse_model(raw_mod, verify=True, tol=1e-5)
        for use_cle in (False, True):
            tag = f"{src_name}_cle{int(use_cle)}"
            if use_cle:
                mod_eff, cle_pairs, cle_diff = apply_cle_auto(fused, tol=1e-5)
            else:
                mod_eff, cle_pairs, cle_diff = copy.deepcopy(fused), 0, 0.0
            onnx_p = cand_dir / f"{tag}.onnx"
            json_p = cand_dir / f"{tag}.eval.json"
            espdl_p = cand_dir / f"{tag}.espdl"
            export_onnx_safe(mod_eff, onnx_p)
            ev = run_eval_val_subprocess(onnx_p, json_p, espdl_path=espdl_p, device="cpu", n_val=n_eval)
            built_models[tag] = (mod_eff, onnx_p, espdl_p)
            ptq0_rows.append(
                {
                    "candidate": tag,
                    "source": src_name,
                    "epoch": ep if ep is not None else "",
                    "run_cle": use_cle,
                    "cle_pairs": cle_pairs,
                    "fuse_diff": fuse_diff,
                    "cle_diff": cle_diff,
                    "fp32_val_pct": round(ev.get("acc_float", 0.0) * 100.0, 3),
                    "int8_val_pct": round(ev["acc_int8"] * 100.0, 3),
                    "drop_pp": ev.get("drop_fp32_int8_pp"),
                    "espdl_kib": ev.get("pesos_kib"),
                    "score": ev.get("score"),
                }
            )

    best_row = max(ptq0_rows, key=lambda r: (r["int8_val_pct"], r["fp32_val_pct"]))
    best_tag = best_row["candidate"]
    best_mod, best_onnx, best_espdl = built_models[best_tag]
    esp_json = best_espdl.with_suffix(".json")

    emit("\n--- PTQ-0 Isolation Matrix (val[512:], CPU) ---")
    for r in ptq0_rows:
        drop_s = f"{r['drop_pp']:+6.3f}" if r.get("drop_pp") is not None else "   n/a"
        kib_s = f"{r['espdl_kib']:.2f}" if r.get("espdl_kib") is not None else "n/a"
        emit(
            f"  {r['candidate']:<18} ep={str(r['epoch']):>4} CLE={str(r['run_cle']):<5} "
            f"| FP32={r['fp32_val_pct']:6.2f}% | int8={r['int8_val_pct']:6.2f}% "
            f"| drop={drop_s} pp | .espdl={kib_s} KiB"
        )
    emit(f"  => Best PTQ-0: {best_tag} (recommended_run_cle={best_row['run_cle']})")

    # Per-layer esp-ppq SNR analysis on val[:512]
    snr_rep = evaluate_on_val(
        best_onnx,
        espdl_path=cand_dir / f"{best_tag}_snr.espdl",
        device="cpu",
        n_val_eval=min(64, n_eval),
        sin_float=True,
        error_report=True,
        verbose=False,
    )
    layer_errors = snr_rep.get("layer_errors", {})
    top10_snr = sorted(
        [{"op": k, "snr": round(float(v), 6)} for k, v in layer_errors.items()],
        key=lambda d: d["snr"],
        reverse=True,
    )[:10]
    emit("\n--- Top-10 Worst esp-ppq Layer SNR (val[:512]) ---")
    for item in top10_snr:
        emit(f"  {item['snr']:.6f}  {item['op']}")

    w_stats = _weight_stats(best_mod)
    mismatches = _scale_mismatches(best_mod, x_calib, esp_json)
    emit(f"\n--- Scale Mismatches (abs_max / KL-4096 vs esp-ppq): {len(mismatches)} observers ---")
    for m in mismatches[:15]:
        emit(
            f"  {m['observer']:<26} abs={m['scale_absmax']} kl={m['scale_kl4096']} "
            f"esp={m['scale_esp_ppq']} (ratio_abs={m['ratio_absmax_esp']})"
        )

    # Unwrap / export parity on best PTQ-0 model (+ existing QAT ONNX if present)
    fq_esp = wrap_pot_qat(best_mod, quantize_aux_ops=True)
    calibrate_pot_qat_esp_ppq(fq_esp, x_calib, esp_ppq_json_path=esp_json)
    fq_abs = wrap_pot_qat(best_mod, quantize_aux_ops=True)
    calibrate_pot_qat(fq_abs, x_calib)

    parity: dict[str, Any] = {
        "best_ptq0_candidate": best_tag,
        "pt_fp32_acc": round(evaluate_torch_acc(best_mod, xv_eval, yv_eval), 5),
        "ort_fp32_acc": round(float(evaluar.accuracy_float(best_onnx, xv_eval, yv_eval)), 5),
        "fakeq_esp_ppq_acc": round(evaluate_torch_acc(fq_esp, xv_eval, yv_eval), 5),
        "fakeq_absmax_acc": round(evaluate_torch_acc(fq_abs, xv_eval, yv_eval), 5),
        "esp_ppq_int8_acc": round(best_row["int8_val_pct"] / 100.0, 5),
    }
    qat_onnx = run_dir / f"{run_name}_qat.onnx"
    if qat_onnx.is_file():
        qat_ev = run_eval_val_subprocess(
            qat_onnx, cand_dir / "existing_qat.eval.json", espdl_path=cand_dir / "existing_qat.espdl", device="cpu", n_val=n_eval
        )
        parity["existing_qat_ort_fp32"] = round(float(evaluar.accuracy_float(qat_onnx, xv_eval, yv_eval)), 5)
        parity["existing_qat_int8"] = round(float(qat_ev["acc_int8"]), 5)

    # Save CSV + JSON
    csv_path = diag_dir / "diag_ptq0_table.csv"
    cols = list(ptq0_rows[0].keys())
    tmp_csv = csv_path.with_suffix(".tmp.csv")
    with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(ptq0_rows)
    tmp_csv.replace(csv_path)

    summary = {
        "run_name": run_name,
        "recommended_fp32_source": best_row["source"],
        "recommended_run_cle": bool(best_row["run_cle"]),
        "best_ptq0_candidate": best_tag,
        "best_ptq0_int8_val": round(best_row["int8_val_pct"] / 100.0, 5),
        "ptq0_matrix": ptq0_rows,
        "top10_snr": top10_snr,
        "weight_stats": w_stats,
        "scale_mismatches": mismatches,
        "parity": parity,
        "test_split_used": False,
    }
    atomic_write_text(diag_dir / "diag_summary.json", json.dumps(summary, indent=2))
    emit(f"\nSaved diagnostics to {diag_dir / 'diag_summary.json'} and {csv_path}")
    return summary


def _extract_esp_ppq_tensor_scales(model_json_path: Path | str) -> dict[str, dict[str, Any]]:
    data = json.loads(Path(model_json_path).read_text(encoding="utf-8"))
    values = data.get("values", {})
    configs = data.get("configs", {})
    out: dict[str, dict[str, Any]] = {}
    for op_name, tensors in configs.items():
        if not isinstance(tensors, dict):
            continue
        for tname, tcfg in tensors.items():
            if not isinstance(tcfg, dict):
                continue
            dom = tcfg.get("dominator", tcfg.get("hash"))
            entry = values.get(str(dom), {}) if dom is not None else {}
            scale = float(entry["scale"]) if isinstance(entry, dict) and "scale" in entry else None
            if scale is None:
                continue
            if tname not in out:
                out[tname] = {
                    "tensor": tname,
                    "op": op_name,
                    "scale": scale,
                    "bit_width": tcfg.get("bit_width"),
                    "state": tcfg.get("state"),
                }
    return out


def diff_esp_ppq_scale_tables(
    ptq_json_path: Path | str, qat_json_path: Path | str
) -> dict[str, Any]:
    """Diffs per-tensor PoT scales between two esp-ppq `.json` exports (weights, activations, biases)."""
    s_ptq = _extract_esp_ppq_tensor_scales(ptq_json_path)
    s_qat = _extract_esp_ppq_tensor_scales(qat_json_path)
    weight_shifts: list[dict[str, Any]] = []
    act_shifts: list[dict[str, Any]] = []
    bias_shifts: list[dict[str, Any]] = []
    for tname in sorted(set(s_ptq) | set(s_qat)):
        a = s_ptq.get(tname)
        b = s_qat.get(tname)
        sc_a = a["scale"] if a else None
        sc_b = b["scale"] if b else None
        if sc_a == sc_b:
            continue
        meta = b or a or {}
        rec = {
            "tensor": tname,
            "op": meta.get("op"),
            "ptq0_scale": sc_a,
            "qat_scale": sc_b,
            "bit_width": meta.get("bit_width"),
            "state": meta.get("state"),
        }
        if tname.endswith(".weight"):
            weight_shifts.append(rec)
        elif tname.endswith(".bias"):
            bias_shifts.append(rec)
        else:
            act_shifts.append(rec)
    total = len(weight_shifts) + len(act_shifts) + len(bias_shifts)
    return {
        "total_shifts": total,
        "n_weight_shifts": len(weight_shifts),
        "n_act_shifts": len(act_shifts),
        "n_bias_shifts": len(bias_shifts),
        "weight_shifts": weight_shifts,
        "act_shifts": act_shifts,
        "bias_shifts": bias_shifts,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    args = ap.parse_args()
    res = run_diag_qat_transfer(args.run_dir, args.run_name, out_dir=args.out_dir, n_val=args.n_val)
    print(json.dumps({"best_ptq0_candidate": res["best_ptq0_candidate"], "parity": res["parity"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
