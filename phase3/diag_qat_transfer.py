"""Fast, reusable diagnostic tool for PTQ-0 collapse, per-layer SNR, and FakeQ->esp-ppq parity.

Strictly Rule 1 compliant: calibrates only on val[:512] and evaluates only on val[512:] (4,488).
Never reads, calibrates on, or evaluates on the official CIFAR-100 test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnx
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
from phase2.quant_hardening import compute_pot_scale
from phase3.eval_val import read_espdl_input_scale, run_eval_val_subprocess
from phase3.quant_hardening import (
    PoTQuantConv2d,
    PoTQuantLinear,
    apply_cle_auto,
    calibrate_pot_qat,
    extract_esp_ppq_scales,
    iter_pot_observers,
    unwrap_pot_qat,
    wrap_pot_qat,
)
from phase3.splits import load_gpu_splits
from phase3.trainer import atomic_write_text


def _tensor_kurtosis(arr: np.ndarray) -> float:
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    if flat.size < 4:
        return 0.0
    centered = flat - flat.mean()
    var = float(np.mean(centered * centered))
    if var <= 1e-12:
        return 0.0
    return float(np.mean(centered**4) / (var * var))


def _pot_exponent(scale: float) -> int:
    return int(round(math.log2(max(float(scale), 1e-12))))


def compute_weight_stats_pytorch(model: nn.Module) -> dict[str, dict[str, float]]:
    """Computes abs_max and kurtosis for every Conv2d / Linear weight tensor in a PyTorch model."""
    stats: dict[str, dict[str, float]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)) and mod.weight is not None:
            arr = mod.weight.detach().cpu().numpy()
            stats[name] = {
                "abs_max": round(float(np.abs(arr).max()), 6),
                "kurtosis": round(_tensor_kurtosis(arr), 4),
            }
    return stats


def compute_weight_stats_onnx(onnx_path: Path | str) -> dict[str, dict[str, float]]:
    """Computes abs_max and kurtosis for weight initializers in an ONNX model."""
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    stats: dict[str, dict[str, float]] = {}
    for init in m.graph.initializer:
        if init.name.endswith(".weight"):
            arr = numpy_helper.to_array(init)
            mod_name = init.name[: -len(".weight")]
            stats[mod_name] = {
                "abs_max": round(float(np.abs(arr).max()), 6),
                "kurtosis": round(_tensor_kurtosis(arr), 4),
            }
    return stats


@torch.no_grad()
def _eval_pytorch_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 512) -> float:
    model.eval()
    ok = 0
    for xb, yb in datos.batches(x, y, bs, shuffle=False):
        ok += int((model(xb).argmax(1) == yb).sum().item())
    return ok / len(x)


def audit_scale_mismatches(
    fused_model: nn.Module,
    esp_ppq_json_path: Path | str,
    x_calib: torch.Tensor,
) -> dict[str, Any]:
    """Compares esp-ppq PoT activation scales vs. PyTorch abs_max PoT activation scales on val[:512]."""
    json_p = Path(esp_ppq_json_path)
    if not json_p.is_file():
        return {"mismatch_count": 0, "compared_count": 0, "mismatches": []}

    esp_scales = extract_esp_ppq_scales(json_p)
    qat_probe = wrap_pot_qat(fused_model, quantize_aux_ops=False).cpu().eval()
    calibrate_pot_qat(qat_probe, x_calib.detach().cpu().float(), calib_mode="abs_max")

    mismatches: list[dict[str, Any]] = []
    compared = 0
    for name, mod in qat_probe.named_modules():
        if not isinstance(mod, (PoTQuantConv2d, PoTQuantLinear)):
            continue
        esp_sc = esp_scales.get(name, {}).get("input")
        if esp_sc is None:
            continue
        compared += 1
        pt_sc = float(compute_pot_scale(mod.act_max).item())
        exp_esp = _pot_exponent(esp_sc)
        exp_pt = _pot_exponent(pt_sc)
        if exp_esp != exp_pt:
            mismatches.append(
                {
                    "module": name,
                    "esp_ppq_scale": esp_sc,
                    "esp_ppq_exp": exp_esp,
                    "pytorch_absmax_scale": pt_sc,
                    "pytorch_absmax_exp": exp_pt,
                    "exp_diff": exp_esp - exp_pt,
                }
            )
    return {
        "mismatch_count": len(mismatches),
        "compared_count": compared,
        "mismatches": mismatches,
    }


def summarize_layer_audit(
    model_label: str,
    ev: dict[str, Any],
    *,
    fused_model: nn.Module | None = None,
    onnx_path: Path | None = None,
    esp_ppq_json_path: Path | None = None,
    x_calib: torch.Tensor | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Builds the per-layer SNR top-K, weight stats, and PoT scale mismatch report for one model."""
    layer_errors = ev.get("layer_errors") or {}
    sorted_ops = sorted(layer_errors.items(), key=lambda kv: float(kv[1]), reverse=True)
    top_ops = [{"op": op, "snr": round(float(val), 6)} for op, val in sorted_ops[:top_k]]

    w_stats: dict[str, dict[str, float]] = {}
    if fused_model is not None:
        w_stats = compute_weight_stats_pytorch(fused_model)
    elif onnx_path is not None and onnx_path.is_file():
        w_stats = compute_weight_stats_onnx(onnx_path)

    worst_kurt = sorted(w_stats.items(), key=lambda kv: kv[1]["kurtosis"], reverse=True)[:top_k]
    scale_cmp = (
        audit_scale_mismatches(fused_model, esp_ppq_json_path, x_calib)
        if (fused_model is not None and esp_ppq_json_path is not None and x_calib is not None)
        else {"mismatch_count": None, "compared_count": 0, "mismatches": []}
    )
    return {
        "label": model_label,
        "acc_float": ev.get("acc_float"),
        "acc_int8": ev.get("acc_int8"),
        "drop_fp32_int8_pp": ev.get("drop_fp32_int8_pp"),
        "top_worst_snr_ops": top_ops,
        "top_weight_kurtosis": [{"module": k, **v} for k, v in worst_kurt],
        "weight_stats": w_stats,
        "scale_mismatch": scale_cmp,
    }


def check_unwrap_export_parity(
    model: nn.Module | None,
    onnx_path: Path | str,
    xva_eval: torch.Tensor,
    yva_eval: torch.Tensor,
    *,
    ev_esp_ppq: dict[str, Any] | None = None,
    recorded_fakeq_val: float | None = None,
) -> dict[str, Any]:
    """Logs PyTorch FakeQ, unwrapped PyTorch FP32, ONNXRuntime FP32, and esp-ppq Int8 side by side."""
    x_cpu = xva_eval.detach().cpu().float()
    y_cpu = yva_eval.detach().cpu()

    fakeq_val = recorded_fakeq_val
    unwrapped_fp32_val: float | None = None
    if model is not None:
        has_observers = len(iter_pot_observers(model)) > 0
        if has_observers:
            fakeq_val = _eval_pytorch_acc(model.cpu().eval(), x_cpu, y_cpu)
            unwrapped = unwrap_pot_qat(model)
            unwrapped_fp32_val = _eval_pytorch_acc(unwrapped.cpu().eval(), x_cpu, y_cpu)
        else:
            unwrapped_fp32_val = _eval_pytorch_acc(model.cpu().eval(), x_cpu, y_cpu)

    onnx_p = Path(onnx_path)
    ort_fp32_val: float | None = None
    if onnx_p.is_file():
        ort_fp32_val = float(evaluar.accuracy_float(onnx_p, x_cpu, y_cpu))

    esp_int8_val = float(ev_esp_ppq["acc_int8"]) if (ev_esp_ppq and "acc_int8" in ev_esp_ppq) else None
    parity = {
        "onnx_path": str(onnx_p),
        "pytorch_fakeq_val": round(fakeq_val, 5) if fakeq_val is not None else None,
        "unwrapped_pytorch_fp32_val": round(unwrapped_fp32_val, 5) if unwrapped_fp32_val is not None else None,
        "onnxruntime_fp32_val": round(ort_fp32_val, 5) if ort_fp32_val is not None else None,
        "esp_ppq_int8_val": round(esp_int8_val, 5) if esp_int8_val is not None else None,
        "pytorch_vs_ort_fp32_pp": (
            round(100.0 * (unwrapped_fp32_val - ort_fp32_val), 4)
            if (unwrapped_fp32_val is not None and ort_fp32_val is not None)
            else None
        ),
        "fakeq_vs_esp_ppq_pp": (
            round(100.0 * (fakeq_val - esp_int8_val), 3)
            if (fakeq_val is not None and esp_int8_val is not None)
            else None
        ),
    }
    return parity


def _infer_run_name(run_dir: Path, explicit_name: str | None = None) -> str:
    if explicit_name:
        return explicit_name
    for pat, suffix in (("*_config.json", "_config.json"), ("*.checkpoint.pth", ".checkpoint.pth")):
        matches = sorted(run_dir.glob(pat))
        if matches:
            return matches[0].name[: -len(suffix)]
    return run_dir.name


def _load_checkpoint_candidates(run_dir: Path, run_name: str) -> list[dict[str, Any]]:
    """Loads best_fp32.pth and final checkpoint EMA/raw states (if present) without touching test."""
    candidates: list[dict[str, Any]] = []

    best_pth = run_dir / "best_fp32.pth"
    if not best_pth.is_file():
        alt = run_dir / f"{run_name}.best_ema_fp32.pth"
        if alt.is_file():
            best_pth = alt

    cfg_fallback: dict[str, Any] | None = None
    if best_pth.is_file():
        payload = torch.load(best_pth, map_location="cpu", weights_only=True)
        model_best, _ = load_student_checkpoint(best_pth)
        cfg_fallback = payload.get("cfg") or getattr(model_best, "cfg", None)
        candidates.append(
            {
                "id": "best_fp32",
                "source": best_pth.name,
                "epoch": payload.get("best_epoch"),
                "model": model_best.eval().cpu(),
            }
        )

    ckpt_pth = run_dir / f"{run_name}.checkpoint.pth"
    if ckpt_pth.is_file():
        ck = torch.load(ckpt_pth, map_location="cpu", weights_only=True)
        ck_cfg = ck.get("cfg") or cfg_fallback
        ck_ep = ck.get("epoch")
        if ck_cfg is not None:
            for key, cid in (("ema_model", "ckpt_ema"), ("model", "ckpt_raw")):
                sd = ck.get(key)
                if sd is not None:
                    m = build_model_from_cfg(ck_cfg)
                    m.load_state_dict(sd)
                    candidates.append(
                        {
                            "id": cid,
                            "source": f"{ckpt_pth.name}[{key}]",
                            "epoch": ck_ep,
                            "model": m.eval().cpu(),
                        }
                    )
    return candidates


def _write_matrix_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    cols = [
        "variant",
        "checkpoint",
        "source",
        "epoch",
        "run_cle",
        "cle_pairs",
        "acc_float",
        "acc_int8",
        "quant_drop_pp",
        "espdl_kib",
        "input_scale",
        "score",
        "tiers",
    ]
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            row = {k: r.get(k, "") for k in cols}
            if isinstance(row["tiers"], list):
                row["tiers"] = ",".join(str(t) for t in row["tiers"])
            w.writerow(row)
    tmp.replace(path)


def run_diagnostic(
    run_dir: Path | str,
    *,
    run_name: str | None = None,
    n_val: int | None = None,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
    splits: dict[str, torch.Tensor] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Runs the PTQ-0 isolation matrix, per-layer SNR/scale audit, and unwrap/export parity check."""
    emit = log or (lambda msg: print(msg, flush=True))
    run_dir = Path(run_dir)
    name = _infer_run_name(run_dir, run_name)
    out_dir = run_dir / "diag_transfer"
    out_dir.mkdir(parents=True, exist_ok=True)

    sp = splits if splits is not None else load_gpu_splits("cpu")
    xcal = sp["xcal"].detach().cpu().float()
    xva_eval = sp["xva_eval"].detach().cpu().float()
    yva_eval = sp["yva_eval"].detach().cpu()
    if n_val is not None:
        xva_eval = xva_eval[: int(n_val)]
        yva_eval = yva_eval[: int(n_val)]

    evaluator = eval_fn or run_eval_val_subprocess
    candidates = _load_checkpoint_candidates(run_dir, name)
    if not candidates:
        raise FileNotFoundError(f"No best_fp32.pth or {name}.checkpoint.pth found in {run_dir}")

    matrix_rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    best_ptq0_row: dict[str, Any] | None = None
    best_ptq0_model: nn.Module | None = None

    for cand in candidates:
        fused_m, fuse_diff = fuse_model(cand["model"], verify=True, tol=1e-5)
        for run_cle in (False, True):
            tag = f"{cand['id']}_cle{'1' if run_cle else '0'}"
            if run_cle:
                prep_m, cle_pairs, cle_diff = apply_cle_auto(fused_m, tol=1e-5)
            else:
                prep_m, cle_pairs, cle_diff = fused_m, 0, 0.0

            onnx_path = out_dir / f"{tag}.onnx"
            espdl_path = out_dir / f"{tag}.espdl"
            eval_json = out_dir / f"{tag}.eval.json"
            export_onnx_safe(prep_m, onnx_path)
            ev = evaluator(
                onnx_path,
                eval_json,
                espdl_path=espdl_path,
                device="cpu",
                error_report=True,
                n_val=n_val,
            )
            esp_json = espdl_path.with_suffix(".json")
            in_scale = read_espdl_input_scale(esp_json)
            row = {
                "variant": tag,
                "checkpoint": cand["id"],
                "source": cand["source"],
                "epoch": cand["epoch"],
                "run_cle": run_cle,
                "cle_pairs": cle_pairs,
                "fuse_diff": fuse_diff,
                "cle_diff": cle_diff,
                "acc_float": ev.get("acc_float"),
                "acc_int8": ev.get("acc_int8"),
                "quant_drop_pp": ev.get("drop_fp32_int8_pp"),
                "espdl_kib": ev.get("pesos_kib"),
                "input_scale": in_scale,
                "score": ev.get("score"),
                "tiers": ev.get("niveles", []),
                "onnx_path": str(onnx_path),
                "espdl_json_path": str(esp_json) if esp_json.is_file() else None,
            }
            matrix_rows.append(row)
            audit = summarize_layer_audit(
                tag,
                ev,
                fused_model=prep_m,
                onnx_path=onnx_path,
                esp_ppq_json_path=esp_json if esp_json.is_file() else None,
                x_calib=xcal,
            )
            audits.append(audit)
            emit(
                f"[diag] {tag:22s} | ep={str(cand['epoch']):>4s} | CLE={int(run_cle)} ({cle_pairs:2d}p) | "
                f"FP32={float(ev.get('acc_float', 0.0)):.2%} -> Int8={float(ev.get('acc_int8', 0.0)):.2%} "
                f"(drop={float(ev.get('drop_fp32_int8_pp', 0.0)):+.2f} pp) | "
                f".espdl={ev.get('pesos_kib')} KiB | in_scale={in_scale} | "
                f"scale_mismatches={audit['scale_mismatch']['mismatch_count']}"
            )
            if best_ptq0_row is None or (
                float(row["acc_int8"] or -1.0),
                float(row["acc_float"] or -1.0),
            ) > (
                float(best_ptq0_row["acc_int8"] or -1.0),
                float(best_ptq0_row["acc_float"] or -1.0),
            ):
                best_ptq0_row = row
                best_ptq0_model = prep_m

    # Existing QAT ONNX audit + parity check (if present in run_dir)
    parity_reports: dict[str, Any] = {}
    if best_ptq0_row is not None:
        parity_reports["best_ptq0"] = check_unwrap_export_parity(
            best_ptq0_model,
            best_ptq0_row["onnx_path"],
            xva_eval,
            yva_eval,
            ev_esp_ppq={"acc_int8": best_ptq0_row["acc_int8"]},
        )

    existing_qat_onnx = run_dir / f"{name}_qat.onnx"
    if existing_qat_onnx.is_file():
        qat_espdl = out_dir / "existing_qat_diag.espdl"
        qat_eval_json = out_dir / "existing_qat_diag.eval.json"
        ev_qat = evaluator(
            existing_qat_onnx,
            qat_eval_json,
            espdl_path=qat_espdl,
            device="cpu",
            error_report=True,
            n_val=n_val,
        )
        audits.append(
            summarize_layer_audit(
                "existing_qat",
                ev_qat,
                onnx_path=existing_qat_onnx,
                esp_ppq_json_path=qat_espdl.with_suffix(".json"),
            )
        )
        recorded_fakeq: float | None = None
        qat_hist_path = run_dir / f"{name}_qat_history.json"
        if qat_hist_path.is_file():
            qh = json.loads(qat_hist_path.read_text(encoding="utf-8"))
            recorded_fakeq = qh.get("best_fakeq_val", qh.get("best_qat_val_acc"))
        parity_reports["existing_qat"] = check_unwrap_export_parity(
            None,
            existing_qat_onnx,
            xva_eval,
            yva_eval,
            ev_esp_ppq=ev_qat,
            recorded_fakeq_val=recorded_fakeq,
        )
        emit(
            f"[diag] existing_qat           | FakeQ={recorded_fakeq} | "
            f"ORT_FP32={parity_reports['existing_qat']['onnxruntime_fp32_val']} | "
            f"esp_ppq_Int8={parity_reports['existing_qat']['esp_ppq_int8_val']}"
        )

    _write_matrix_csv(out_dir / "ptq0_matrix.csv", matrix_rows)
    atomic_write_text(out_dir / "ptq0_matrix.json", json.dumps(matrix_rows, indent=2))
    atomic_write_text(out_dir / "snr_scale_audit.json", json.dumps(audits, indent=2))
    atomic_write_text(out_dir / "parity_check.json", json.dumps(parity_reports, indent=2))

    report = {
        "run_name": name,
        "run_dir": str(run_dir),
        "test_split_used": False,
        "ptq0_matrix": matrix_rows,
        "recommended_ptq0": best_ptq0_row,
        "snr_scale_audit": audits,
        "parity_check": parity_reports,
    }
    atomic_write_text(out_dir / "diagnostic_report.json", json.dumps(report, indent=2))
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--n-val", type=int, default=None)
    args = ap.parse_args()

    rep = run_diagnostic(args.run_dir, run_name=args.run_name, n_val=args.n_val)
    rec = rep.get("recommended_ptq0") or {}
    print(
        f"[diag] recommended_ptq0={rec.get('variant')} "
        f"(checkpoint={rec.get('checkpoint')}, run_cle={rec.get('run_cle')}, "
        f"val_int8={rec.get('acc_int8')})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
