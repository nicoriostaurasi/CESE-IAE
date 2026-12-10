"""Offline verification suite for phase2/ modules and notebooks/optimizacion_phase2_colab.ipynb."""

from __future__ import annotations

import ast
import copy
import json
import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase2.exp07_narrow_optuna import should_trigger_exp07
from phase2.ledger import make_ledger_row, upsert_ledger_row
from phase2.models import (
    BRONCE_CFG,
    EXPERIMENT_SPECS,
    ConfigurableNet,
    PrunedBronceNet,
    build_model_from_cfg,
    export_onnx_safe,
    fuse_model,
    load_student_checkpoint,
)
from phase2.pruning import (
    convert_bronce_to_prunable,
    prune_bronce_phase1_internal,
    prune_bronce_phase2_stage2_outer,
    prune_bronce_phase2_stage3_outer,
    prune_dws_stage,
)
from phase2.quant_hardening import (
    apply_cle_auto,
    apply_cle_basic_blocks,
    apply_cle_dws,
    unwrap_pot_qat,
    wrap_pot_qat,
)
from phase2.run_exp import freeze_exp08_portfolio, run_preflight_all
from phase2.screen_arch import screen_onnx_model, screen_pytorch_module
from phase2.trainer import ModelEMA, build_param_groups


def test_qarep_stem_qadw_and_ema_warmup() -> None:
    # Verify EXP-06a with stem_qarep=True, qa_dw=True has identical fused footprint to plain DWS
    cfg_qa = copy.deepcopy(EXPERIMENT_SPECS["EXP-06a"]["cfg"])
    cfg_plain = copy.deepcopy(cfg_qa)
    cfg_plain["stem_qarep"] = False
    cfg_plain["qa_dw"] = False
    for st in cfg_plain["stages"]:
        if len(st) > 4 and isinstance(st[4], dict):
            st[4]["qa_dw"] = False

    m_qa = ConfigurableNet(cfg_qa)
    m_plain = ConfigurableNet(cfg_plain)
    assert sum(p.numel() for p in m_qa.parameters()) > sum(p.numel() for p in m_plain.parameters())

    torch.manual_seed(7)
    m_qa.train()
    m_plain.train()
    for _ in range(3):
        xb_init = torch.randn(8, 3, 32, 32)
        _ = m_qa(xb_init)
        _ = m_plain(xb_init)
    m_qa.eval()
    m_plain.eval()

    fused_qa, fdiff = fuse_model(m_qa, verify=True, tol=1e-5)
    assert fdiff < 1e-5, f"Depthwise QARep fusion diff too high: {fdiff}"

    rep_qa = screen_pytorch_module(m_qa, name="exp06a_qa")
    rep_plain = screen_pytorch_module(m_plain, name="exp06a_plain")
    assert rep_qa["parametros"] == rep_plain["parametros"]
    assert rep_qa["macs"] == rep_plain["macs"]
    assert rep_qa["pico_activaciones_bytes"] == rep_plain["pico_activaciones_bytes"]
    assert rep_qa["pred_espdl_bytes"] == rep_plain["pred_espdl_bytes"]

    _, n_cle_qa, cdiff_qa = apply_cle_auto(fused_qa, tol=1e-5)
    assert n_cle_qa == 9, f"Expected 9 full-chain CLE pairs on EXP-06a, got {n_cle_qa}"
    assert cdiff_qa < 1e-5

    pgs = build_param_groups(m_qa, wd=2e-4, wd_dw_mult=0.20)
    assert len(pgs) == 3

    m_pruned_qa, _ = prune_dws_stage(m_qa, 2, 80)
    rep_pqa = screen_pytorch_module(m_pruned_qa, name="exp06a_qa_pruned")
    assert rep_pqa["valid"] and rep_pqa["pred_espdl_bytes"] < rep_qa["pred_espdl_bytes"]

    m_02a = build_model_from_cfg(copy.deepcopy(EXPERIMENT_SPECS["EXP-02a"]["cfg"]))
    m_02a.train()
    _ = m_02a(torch.randn(8, 3, 32, 32))
    m_02a.eval()
    f_02a, _ = fuse_model(m_02a, verify=True, tol=1e-5)
    _, n_cle_02a, cdiff_02a = apply_cle_auto(f_02a, tol=1e-5)
    assert n_cle_02a == 13, f"Expected 13 CLE pairs (12 sequential + 1 BasicBlock) on EXP-02a, got {n_cle_02a}"
    assert cdiff_02a < 1e-5

    lin = torch.nn.Linear(4, 2)
    torch.nn.init.zeros_(lin.weight)
    ema = ModelEMA(lin, decay=0.999)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    ema.update(lin)
    w_val = float(ema.ema.weight.mean().item())
    assert abs(w_val - (9.0 / 11.0)) < 1e-5, f"Unexpected EMA warmup weight after step 1: {w_val}"
    print(f"[PASS] test_qarep_stem_qadw_and_ema_warmup (qa_dw fuse_diff={fdiff:.2e}, EXP-06a CLE={n_cle_qa}, EXP-02a CLE={n_cle_02a})")


def test_preflight_all() -> None:
    rows = {r["exp_id"]: r for r in run_preflight_all()}
    for eid in ("EXP-01", "EXP-01b", "EXP-02a", "EXP-04", "EXP-06a"):
        assert rows[eid]["valid"] and rows[eid]["gate_ok"], f"Pre-flight failed for {eid}: {rows[eid]}"
        assert rows[eid]["n_clip"] == 0, f"Unexpected Clip ops in {eid}"
    assert rows["EXP-01"]["peak_ram_kib"] <= 24.0
    assert rows["EXP-06a"]["peak_ram_kib"] <= 16.0
    assert rows["EXP-06a"]["pred_espdl_kib"] <= 61.0
    assert rows["EXP-06a"]["macs_m"] <= 1.95
    assert not rows["EXP-06b"]["gate_ok"], "EXP-06b should trip MACs pre-flight gate cleanly"
    print("[PASS] test_preflight_all")


def test_t029_checkpoint_fuse_cle_and_exp03_pruner() -> None:
    ckpt = REPO_ROOT / "checkpoints" / "optuna_t029_competition" / "optuna_t029_competition.best.pth"
    assert ckpt.is_file(), f"Missing {ckpt}"
    m, _ = load_student_checkpoint(ckpt)
    assert isinstance(m, ConfigurableNet)

    fused, fuse_diff = fuse_model(m, verify=True, tol=1e-5)
    assert fuse_diff < 1e-5
    cle_m, n_cle, cle_diff = apply_cle_dws(fused, tol=1e-5)
    assert n_cle == 13, f"Expected 13 full-chain CLE pairs on t029, got {n_cle}"
    assert cle_diff < 1e-5

    # EXP-03 DWS iterative channel shaver (c3 112->96->80, c2 80->64, c3 80->72)
    cur = m
    prev_rep = screen_pytorch_module(cur, name="t029_step0")
    x = torch.randn(2, 3, 32, 32)
    for step_idx, (st_idx, nw) in enumerate(((2, 96), (2, 80), (1, 64), (2, 72)), start=1):
        cur, sal = prune_dws_stage(cur, st_idx, nw)
        assert sal >= 0.0
        with torch.no_grad():
            assert cur(x).shape == (2, 100)
        # Reload test via cfg
        reloaded = ConfigurableNet(cur.cfg)
        reloaded.load_state_dict(cur.state_dict(), strict=True)
        rep = screen_pytorch_module(reloaded, name=f"t029_step{step_idx}")
        assert rep["valid"] and rep["n_clip"] == 0
        assert rep["pred_espdl_bytes"] < prev_rep["pred_espdl_bytes"]
        assert rep["macs"] < prev_rep["macs"]
        prev_rep = rep
    print(f"[PASS] test_t029_checkpoint_fuse_cle_and_exp03_pruner (fuse_diff={fuse_diff:.2e}, cle_diff={cle_diff:.2e})")


def test_exp04_and_exp05_cle_qat_and_bronce_pruner() -> None:
    # EXP-04: plata_ancha
    m4 = build_model_from_cfg(copy.deepcopy(EXPERIMENT_SPECS["EXP-04"]["cfg"]))
    fused4, fdiff4 = fuse_model(m4, verify=True, tol=1e-5)
    cle4, pairs4, cdiff4 = apply_cle_auto(fused4, tol=1e-5)
    assert pairs4 == 3, f"Expected 3 Basic CLE pairs on plata_ancha, got {pairs4}"
    assert fdiff4 < 1e-5 and cdiff4 < 1e-5
    qat4 = unwrap_pot_qat(wrap_pot_qat(cle4))
    with tempfile.TemporaryDirectory() as tmp:
        onnx_p = Path(tmp) / "exp04.onnx"
        export_onnx_safe(qat4, onnx_p)
        import onnx
        rep4 = screen_onnx_model(onnx.load(str(onnx_p)), name="exp04")
        assert rep4["valid"] and rep4["pico_activaciones_kib"] <= 24.0

    # EXP-05: Bronce base -> PrunedBronceNet -> 3 Phase 1 steps + 2 Phase 2 outer steps
    m5_raw = build_model_from_cfg(copy.deepcopy(BRONCE_CFG))
    m5 = convert_bronce_to_prunable(m5_raw)
    fused5, _ = fuse_model(m5, verify=True, tol=1e-5)
    _, pairs5, cdiff5 = apply_cle_basic_blocks(fused5, tol=1e-5)
    assert pairs5 == 5 and cdiff5 < 1e-5

    cur = m5
    prev_rep = screen_pytorch_module(cur, name="bronce_step0")
    x = torch.randn(2, 3, 32, 32)
    schedule = [
        lambda mod: prune_bronce_phase1_internal(mod, [20, 20, 32, 32, 48]),
        lambda mod: prune_bronce_phase1_internal(mod, [16, 16, 24, 24, 40]),
        lambda mod: prune_bronce_phase1_internal(mod, [12, 12, 20, 20, 32]),
        lambda mod: prune_bronce_phase2_stage3_outer(mod, 48),
        lambda mod: prune_bronce_phase2_stage2_outer(mod, 32),
    ]
    for idx, fn in enumerate(schedule, start=1):
        cur = fn(cur)
        with torch.no_grad():
            assert cur(x).shape == (2, 100)
        reloaded = PrunedBronceNet(cur.cfg["pruned_bronce_spec"])
        reloaded.load_state_dict(cur.state_dict(), strict=True)
        rep = screen_pytorch_module(reloaded, name=f"bronce_step{idx}")
        assert rep["valid"] and rep["n_clip"] == 0
        assert rep["pred_espdl_bytes"] < prev_rep["pred_espdl_bytes"]
        assert rep["macs"] < prev_rep["macs"]
        prev_rep = rep
    print(f"[PASS] test_exp04_and_exp05_cle_qat_and_bronce_pruner (final Bronce step5 espdl~={prev_rep['pred_espdl_kib']} KiB, MACs={prev_rep['macs_m']}M)")


def test_cle_double_dtype_fallback() -> None:
    m_02a = build_model_from_cfg(copy.deepcopy(EXPERIMENT_SPECS["EXP-02a"]["cfg"]))
    m_02a.eval()
    fused, _ = fuse_model(m_02a, verify=True, tol=1e-5)
    fused64 = fused.double()

    _, n_dws, diff_dws = apply_cle_dws(fused64, tol=1e-5)
    _, n_basic, diff_basic = apply_cle_basic_blocks(fused64, tol=1e-5)
    _, n_auto, diff_auto = apply_cle_auto(fused64, tol=1e-5)
    assert n_dws > 0 and n_basic > 0 and n_auto == n_dws + n_basic
    assert max(diff_dws, diff_basic, diff_auto) < 1e-10
    print(f"[PASS] test_cle_double_dtype_fallback (diff_auto={diff_auto:.2e})")


def test_ledger_gates_and_notebook_integrity() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        csv_p = tmp_p / "experiments_phase2.csv"
        row_high = make_ledger_row(
            exp_id="EXP-01",
            step=0,
            git_sha="test",
            seed=42,
            arch_desc="test",
            act="relu",
            kd_type="dkd",
            cle_pairs=6,
            qat_epochs=30,
            eval_res={
                "parametros": 60000,
                "pesos_bytes": 90000,
                "pesos_kib": 87.89,
                "pico_activaciones_kib": 20.0,
                "macs": 3000000,
                "acc_float": 0.66,
                "acc_int8": 0.65,
                "score": 0.058,
                "clears_bronce_buf": True,
                "clears_plata_buf": True,
                "clears_oro_buf": False,
            },
            status="PASS",
        )
        upsert_ledger_row(csv_p, row_high)
        trig, best_s = should_trigger_exp07(csv_p, threshold=0.0600)
        assert not trig and best_s == 0.058

        blocked = False
        try:
            freeze_exp08_portfolio(
                ledger_path=csv_p,
                runs_dir=tmp_p,
                out_dir=tmp_p / "out",
                human_approved_gate_b=False,
                run_official_test=False,
            )
        except PermissionError:
            blocked = True
        assert blocked, "EXP-08 must raise PermissionError without Gate B approval"

    # Rule 1 check on phase2 package (excluding explicit EXP-08 freeze function & comments)
    eval_src = (REPO_ROOT / "phase2" / "eval_val.py").read_text(encoding="utf-8")
    assert 'd["test"]' not in eval_src and "d['test']" not in eval_src

    # Notebook JSON + AST compile check
    nb_path = REPO_ROOT / "notebooks" / "optimizacion_phase2_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code_cells:
        src = "".join(c["source"])
        ast.parse(src)
        compile(src, f"<nb:{c.get('id')}>", "exec")
    print(f"[PASS] test_ledger_gates_and_notebook_integrity ({len(code_cells)} code cells verified)")


if __name__ == "__main__":
    test_preflight_all()
    test_qarep_stem_qadw_and_ema_warmup()
    test_t029_checkpoint_fuse_cle_and_exp03_pruner()
    test_exp04_and_exp05_cle_qat_and_bronce_pruner()
    test_cle_double_dtype_fallback()
    test_ledger_gates_and_notebook_integrity()
    print("\nALL PHASE 2 OFFLINE TESTS PASSED!")
