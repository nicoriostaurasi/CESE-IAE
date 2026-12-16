"""Deterministic CPU tests for Phase 4 wd_fc_mult, activation-overflow regularization, and notebook defaults."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from phase2.models import build_model_from_cfg, fuse_model
from phase4 import colab_runner, quant_hardening, trainer
from phase4.quant_hardening import (
    PoTQuantAct,
    PoTQuantConv2d,
    PoTQuantLinear,
    PoTQuantPool,
    PoTQuantResidualBlock,
    collect_and_clear_act_overflow,
    enable_overflow_tracking,
    iter_pot_observers,
    quiet_esp_ppq_io,
    run_pot_qat,
    unwrap_pot_qat,
    wrap_pot_qat,
)
from phase4.trainer import build_param_groups

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO_ROOT / "notebooks" / "entrenamiento_phase4_colab.ipynb"


def _synth(n: int = 16, seed: int = 11) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    xtr = torch.randn(n, 3, 32, 32, generator=g)
    ytr = torch.arange(n) % 100
    xva = torch.randn(12, 3, 32, 32, generator=g)
    yva = torch.arange(12) % 100
    return xtr, ytr, xva, yva


# ---------------------------------------------------------------------------
# 1. Targeted linear weight decay (wd_fc_mult) & exact partition
# ---------------------------------------------------------------------------


def test_build_param_groups_partitions_exp01_c3_96_with_wd_fc_mult(tmp_path):
    rc = colab_runner.RunConfig.for_spec("EXP-01-c3_96", run_name="test_wd", run_dir=tmp_path)
    model = build_model_from_cfg(colab_runner.resolve_cfg(rc))

    wd = 3e-4
    wd_dw_mult = 0.10
    wd_fc_mult = 2.0
    groups = build_param_groups(model, wd=wd, wd_dw_mult=wd_dw_mult, wd_fc_mult=wd_fc_mult)

    trainable = [p for p in model.parameters() if p.requires_grad]
    assigned = [p for g in groups for p in g["params"]]
    assert len(assigned) == len(trainable)
    assert len({id(p) for p in assigned}) == len(trainable)
    assert {id(p) for p in assigned} == {id(p) for p in trainable}

    by_id: dict[int, float] = {}
    for g in groups:
        for p in g["params"]:
            by_id[id(p)] = float(g["weight_decay"])

    dw_ids = {
        id(m.weight)
        for m in model.modules()
        if isinstance(m, nn.Conv2d) and m.groups > 1 and m.groups == m.in_channels
    }
    fc_ids = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear) and m.weight.ndim == 2}
    assert len(dw_ids) > 0 and len(fc_ids) == 1

    for name, p in model.named_parameters():
        got = by_id[id(p)]
        if p.ndim <= 1 or name.endswith(".bias"):
            assert got == pytest.approx(0.0)
        elif id(p) in fc_ids:
            assert got == pytest.approx(wd * wd_fc_mult)
        elif id(p) in dw_ids:
            assert got == pytest.approx(wd * wd_dw_mult)
        else:
            assert got == pytest.approx(wd)


# ---------------------------------------------------------------------------
# 2. Activation-overflow regularization, quiet I/O, and clean unwrap
# ---------------------------------------------------------------------------


def test_activation_overflow_zero_below_limit_and_positive_gradients_above_limit():
    torch.manual_seed(0)
    lin = nn.Linear(8, 4, bias=False)
    mod = wrap_pot_qat(nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, bias=True), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), lin), quantize_aux_ops=True)
    mod.train()
    for obs in iter_pot_observers(mod):
        obs.act_max.fill_(127.0)  # scale = 1.0 -> limit = 127.0
        obs.initialized.fill_(True)
        obs.freeze_scales = True

    enable_overflow_tracking(mod, True)

    # Case A: |x| <= 127 * scale -> zero overflow penalty
    x_safe = torch.full((4, 3, 8, 8), 0.1)
    _ = mod(x_safe)
    ov_safe = collect_and_clear_act_overflow(mod)
    assert float(ov_safe.item()) == pytest.approx(0.0)
    assert all(o._last_overflow is None for o in iter_pot_observers(mod))

    # Case B: |x| > 127 * scale -> positive overflow penalty and finite gradient w.r.t. weights
    x_big = torch.full((4, 3, 8, 8), 200.0)
    _ = mod(x_big)
    ov_big = collect_and_clear_act_overflow(mod)
    assert float(ov_big.item()) > 0.0
    assert all(o._last_overflow is None for o in iter_pot_observers(mod))

    mod.zero_grad(set_to_none=True)
    ov_big.backward()
    conv_w = next(m.conv.weight for m in mod.modules() if isinstance(m, PoTQuantConv2d))
    assert conv_w.grad is not None and torch.isfinite(conv_w.grad).all()
    assert float(conv_w.grad.abs().max().item()) > 0.0


def test_run_pot_qat_with_overflow_lambda_and_quiet_io():
    cfg = {"stem": [8, "conv_s1"], "act": "relu", "stages": [["dws", 16, 1, 2]], "head": None}
    torch.manual_seed(0)
    fused, _ = fuse_model(build_model_from_cfg(cfg), verify=False)
    xtr, ytr, xva, yva = _synth(16)

    unwrapped, info = run_pot_qat(
        fused,
        xtr,
        ytr,
        xva,
        yva,
        x_calib=xva,
        epochs=2,
        bs=8,
        lr=1e-4,
        warmup_epochs=1,
        quantize_aux_ops=True,
        freeze_act_scales=True,
        calib_mode="kl",
        kure_lambda=0.0,
        act_overflow_lambda=1e-3,
        log=lambda _m: None,
    )
    assert info["act_overflow_lambda"] == pytest.approx(1e-3)
    assert "max_act_overflow" in info and info["max_act_overflow"] >= 0.0
    assert "unwrapped_pytorch_fp32_val" in info and isinstance(info["unwrapped_pytorch_fp32_val"], float)

    for m in unwrapped.modules():
        assert not isinstance(m, (PoTQuantAct, PoTQuantPool, PoTQuantResidualBlock, PoTQuantConv2d, PoTQuantLinear))
        assert len(m._forward_hooks) == 0
        assert not hasattr(m, "track_overflow")
        assert not hasattr(m, "_last_overflow")

    # Verify quiet_esp_ppq_io captures Python stdout and stderr cleanly
    with quiet_esp_ppq_io():
        print("NOISY_STDOUT_BANNER")
        print("NOISY_STDERR_BANNER", file=sys.stderr)


# ---------------------------------------------------------------------------
# 3. Fingerprinting with wd_fc_mult & qat_act_overflow_lambda
# ---------------------------------------------------------------------------


def test_fingerprints_track_wd_fc_mult_and_overflow_lambda(tmp_path):
    base = colab_runner.RunConfig.for_spec("EXP-01-c3_96", run_name="fp", run_dir=tmp_path)
    fc2 = colab_runner.RunConfig.for_spec("EXP-01-c3_96", run_name="fp", run_dir=tmp_path, wd_fc_mult=2.0)
    ov = colab_runner.RunConfig.for_spec("EXP-01-c3_96", run_name="fp", run_dir=tmp_path, qat_act_overflow_lambda=1e-3)

    assert base.fp32_fingerprint() != fc2.fp32_fingerprint()
    assert base.post_fingerprint("abc", git_sha="4ed09e9") == fc2.post_fingerprint("abc", git_sha="4ed09e9")

    assert base.fp32_fingerprint() == ov.fp32_fingerprint()
    assert base.post_fingerprint("abc", git_sha="4ed09e9") != ov.post_fingerprint("abc", git_sha="4ed09e9")


# ---------------------------------------------------------------------------
# 4. Notebook defaults & structural integrity
# ---------------------------------------------------------------------------


def test_notebook_fresh_fp32_defaults_and_empty_outputs():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(str(NOTEBOOK), as_version=4)
    nbformat.validate(nb)

    emoji_re = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    by_id = {c.get("id"): c for c in nb.cells}
    for idx, c in enumerate(nb.cells):
        src = c.source
        assert not emoji_re.search(src), f"Emoji found in {idx} {c.get('id')}"
        if c["cell_type"] == "code":
            ast.parse(src)
            assert c.get("outputs", []) == []
            assert c.get("execution_count") is None
            assert "phase2.colab_runner" not in src
            assert "phase3" not in src

    sec5 = by_id["sec-5-config-code"]["source"]
    for needle in (
        'EXP_SPEC = "EXP-01-c2_76_c3_84"',
        'RUN_NAME = "exp01_c2_76_c3_84_p4_long350_reglite"',
        "ANNEAL_EPOCHS = 10",
        "WD = 2.5e-4",
        "CUTMIX_PROB = 0.20",
        "TRIVIAL_AUG_PROB = 0.35",
        "WD_DW_MULT = 0.10",
        "WD_FC_MULT = 2.0",
        "PREFER_ANNEALED_CHECKPOINT = False",
        "RUN_CLE = True",
        "FORCE_RERUN_POST = False",
        "QAT_LR = 5e-5",
        "QAT_TWO_STAGE = False",
        "QAT_STAGE1_UNFROZEN_EPOCHS = 5 if QAT_TWO_STAGE else 0",
        "QAT_SELF_KD_ALPHA = 0.80",
        "KURE_LAMBDA = 0.0",
        "QAT_ACT_OVERFLOW_LAMBDA = 0.0",
        "wd_fc_mult=WD_FC_MULT",
        "qat_act_overflow_lambda=QAT_ACT_OVERFLOW_LAMBDA",
    ):
        assert needle in sec5
