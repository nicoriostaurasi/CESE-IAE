"""Ledger (experiments_phase2.csv), config/command serialization, and HITL Gate reporting."""

from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LEDGER_COLUMNS = [
    "exp_id",
    "step",
    "timestamp",
    "git_sha",
    "seed",
    "arch_desc",
    "act",
    "kd_type",
    "cle_pairs",
    "qat_epochs",
    "params",
    "espdl_bytes",
    "espdl_kib",
    "peak_ram_kib",
    "macs",
    "val_fp32_acc",
    "val_int8_acc",
    "quant_drop_pp",
    "est_score",
    "clears_bronce",
    "clears_plata",
    "clears_oro",
    "status",
    "notes",
]


def current_git_sha(repo_root: Path) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() or "unknown"


def write_run_metadata(
    run_dir: Path,
    *,
    config_payload: dict[str, Any],
    cli_command: str,
    screen_report: dict[str, Any] | None = None,
) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp_cfg = run_dir / "config.tmp.json"
    tmp_cfg.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    tmp_cfg.replace(run_dir / "config.json")

    tmp_sh = run_dir / "command.tmp.sh"
    tmp_sh.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n" + cli_command.strip() + "\n",
        encoding="utf-8",
    )
    tmp_sh.replace(run_dir / "command.sh")

    if screen_report is not None:
        tmp_scr = run_dir / "screen_arch.tmp.json"
        tmp_scr.write_text(json.dumps(screen_report, indent=2), encoding="utf-8")
        tmp_scr.replace(run_dir / "screen_arch.json")


def make_ledger_row(
    *,
    exp_id: str,
    step: int | str,
    git_sha: str,
    seed: int,
    arch_desc: str,
    act: str,
    kd_type: str,
    cle_pairs: int,
    qat_epochs: int,
    eval_res: dict[str, Any],
    status: str,
    notes: str = "",
) -> dict[str, Any]:
    fp32 = eval_res.get("acc_float")
    int8 = eval_res.get("acc_int8")
    drop = eval_res.get("drop_fp32_int8_pp")
    if drop is None and fp32 is not None and int8 is not None:
        drop = round((float(fp32) - float(int8)) * 100.0, 3)

    return {
        "exp_id": exp_id,
        "step": str(step),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha,
        "seed": seed,
        "arch_desc": arch_desc,
        "act": act,
        "kd_type": kd_type,
        "cle_pairs": int(cle_pairs),
        "qat_epochs": int(qat_epochs),
        "params": int(eval_res.get("parametros", 0)),
        "espdl_bytes": int(eval_res.get("pesos_bytes", eval_res.get("pred_espdl_bytes", 0))),
        "espdl_kib": round(float(eval_res.get("pesos_kib", eval_res.get("pred_espdl_kib", 0.0))), 2),
        "peak_ram_kib": round(float(eval_res.get("pico_activaciones_kib", 0.0)), 2),
        "macs": int(eval_res.get("macs", 0)),
        "val_fp32_acc": round(float(fp32), 5) if fp32 is not None else "",
        "val_int8_acc": round(float(int8), 5) if int8 is not None else "",
        "quant_drop_pp": drop if drop is not None else "",
        "est_score": round(float(eval_res.get("score") or eval_res.get("est_score") or 0.0), 5),
        "clears_bronce": bool(eval_res.get("clears_bronce_buf", False)),
        "clears_plata": bool(eval_res.get("clears_plata_buf", False)),
        "clears_oro": bool(eval_res.get("clears_oro_buf", False)),
        "status": status,
        "notes": notes,
    }


def upsert_ledger_row(ledger_path: Path, row: dict[str, Any]) -> None:
    """Atomically appends or replaces a (exp_id, step) entry in experiments_phase2.csv."""
    ledger_path = Path(ledger_path)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if ledger_path.is_file():
        with ledger_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for existing in reader:
                if existing.get("exp_id") == row["exp_id"] and existing.get("step") == str(row["step"]):
                    continue
                rows.append(existing)
    clean_row = {col: row.get(col, "") for col in LEDGER_COLUMNS}
    rows.append(clean_row)

    tmp = ledger_path.with_suffix(".tmp.csv")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(ledger_path)


def load_ledger_rows(ledger_path: Path) -> list[dict[str, Any]]:
    ledger_path = Path(ledger_path)
    if not ledger_path.is_file():
        return []
    with ledger_path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def best_competition_score(ledger_path: Path) -> tuple[float | None, dict[str, Any] | None]:
    """Returns (best_score, row) among passing Competition entries (val_int8 >= 0.640 & Bronce HW)."""
    best_s: float | None = None
    best_r: dict[str, Any] | None = None
    for r in load_ledger_rows(ledger_path):
        if str(r.get("clears_bronce")).lower() != "true":
            continue
        try:
            acc = float(r["val_int8_acc"])
            sc = float(r["est_score"])
        except (KeyError, TypeError, ValueError):
            continue
        if acc >= 0.640 and (best_s is None or sc < best_s):
            best_s = sc
            best_r = r
    return best_s, best_r


def format_tracking_board_markdown(ledger_path: Path) -> str:
    rows = load_ledger_rows(ledger_path)
    # Pick best passing row per exp_id (lowest score for Comp/Plata/Bronce, highest int8 for Oro)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(r["exp_id"], []).append(r)

    header = (
        "| Exp ID | Step | Status | Val FP32 (%) | Val `int8` (%) | Drop (pp) | "
        "`.espdl` (KiB) | RAM (KiB) | MACs (M) | Est. Score | Gate Result |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
    )
    lines = [header]
    for exp_id in sorted(grouped):
        cands = grouped[exp_id]
        passing = [c for c in cands if c.get("status") == "PASS"]
        if passing:
            if "06" in exp_id:
                pick = max(passing, key=lambda c: float(c.get("val_int8_acc") or 0.0))
            else:
                pick = min(passing, key=lambda c: float(c.get("est_score") or 999.0))
        else:
            pick = cands[-1]

        def _pct(v: Any) -> str:
            return f"{float(v) * 100:.2f}" if v not in ("", None) else "—"

        tiers = []
        if str(pick.get("clears_bronce")).lower() == "true":
            tiers.append("Bronce")
        if str(pick.get("clears_plata")).lower() == "true":
            tiers.append("Plata")
        if str(pick.get("clears_oro")).lower() == "true":
            tiers.append("Oro")
        macs_m = f"{int(pick['macs']) / 1e6:.2f}" if pick.get("macs") else "—"
        lines.append(
            f"| **{exp_id}** | {pick.get('step', '0')} | `{pick.get('status', 'TODO')}` | "
            f"{_pct(pick.get('val_fp32_acc'))} | **{_pct(pick.get('val_int8_acc'))}** | "
            f"{pick.get('quant_drop_pp') or '—'} | {pick.get('espdl_kib') or '—'} | "
            f"{pick.get('peak_ram_kib') or '—'} | {macs_m} | {pick.get('est_score') or '—'} | "
            f"{', '.join(tiers) or 'FAIL'} |"
        )
    return "\n".join(lines)
