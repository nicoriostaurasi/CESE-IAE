"""Regression tests for Phase 3 PoT-QAT v2 transfer, annealing handoff, diagnostics, and notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from phase2.models import build_model_from_cfg, fuse_model
from phase2.quant_hardening import compute_pot_scale
from phase3 import colab_runner, diag_qat_transfer, quant_hardening, trainer
from phase3.quant_hardening import (
    PoTQuantAct,
    PoTQuantConv2d,
    PoTQuantLinear,
    PoTQuantPool,
    PoTQuantResidualBlock,
    calibrate_pot_qat,
    compute_kure_loss,
    iter_pot_observers,
    run_pot_qat,
    unwrap_pot_qat,
    wrap_pot_qat,
)
from phase3.trainer import anneal_lr_at, train_recipe_v2

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO_ROOT / "notebooks" / "entrenamiento_phase3_colab.ipynb"

TINY_CFG = {
    "stem": [4, "conv_s1_maxpool"],
    "act": "relu",
    "stages": [["basic", 4, 1, 1], ["dws", 8, 1, 2]],
    "head": None,
}


def _tiny_data(n_train: int = 32, n_val: int = 24, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    xtr = torch.randn(n_train, 3, 32, 32, generator=g)
    ytr = torch.randint(0, 100, (n_train,), generator=g)
    xva = torch.randn(n_val, 3, 32, 32, generator=g)
    yva = torch.randint(0, 100, (n_val,), generator=g)
    return xtr, ytr, xva, yva


def _make_mock_esp_ppq_json(path: Path) -> tuple[Path, dict[str, float]]:
    """Builds a mock esp-ppq model.json matching esp-ppq's exact configs/values schema for TINY_CFG."""
    expected_scales = {
        "features.0.0": 0.015625,
        "features.2.c1.0": 0.125,
        "features.2.c2.0": 0.25,
        "features.2.main": 0.5,
        "features.2.output": 0.5,
        "features.3.dw.0": 0.5,
        "features.3.pw.0": 0.0625,
        "pool.in": 0.25,
        "pool.out": 0.125,
        "fc.in": 0.125,
        "fc.out": 0.25,
    }
    values = {
        "100": {"scale": 0.015625, "zero_point": 0.0},
        "101": {"scale": 0.0078125, "zero_point": 0.0},
        "102": {"scale": 0.125, "zero_point": 0.0},
        "103": {"scale": 0.25, "zero_point": 0.0},
        "104": {"scale": 0.5, "zero_point": 0.0},
        "105": {"scale": 0.0625, "zero_point": 0.0},
    }

    def _entry(h: str, state: str = "ACTIVATED") -> dict:
        return {"bit_width": 8, "state": state, "hash": int(h), "dominator": int(h)}

    payload = {
        "configs": {
            "/features/features.0/features.0.0/Conv": {
                "input": _entry("100"),
                "features.0.0.weight": _entry("101"),
                "features.0.0.bias": _entry("101", "PASSIVE"),
                "/features/features.0/features.0.1/Relu_output_0": _entry("102"),
            },
            "/features/features.2/c1/c1.0/Conv": {
                "/features/features.1/MaxPool_output_0": _entry("102", "OVERLAPPED"),
                "features.2.c1.0.weight": _entry("101"),
                "features.2.c1.0.bias": _entry("101", "PASSIVE"),
                "/features/features.2/c1/c1.1/Relu_output_0": _entry("103"),
            },
            "/features/features.2/c2/c2.0/Conv": {
                "/features/features.2/c1/c1.1/Relu_output_0": _entry("103", "OVERLAPPED"),
                "features.2.c2.0.weight": _entry("101"),
                "features.2.c2.0.bias": _entry("101", "PASSIVE"),
                "/features/features.2/c2/c2.0/Conv_output_0": _entry("104", "PASSIVE"),
            },
            "/features/features.2/Add": {
                "/features/features.2/c2/c2.0/Conv_output_0": _entry("104", "PASSIVE"),
                "/features/features.1/MaxPool_output_0": _entry("104", "PASSIVE"),
                "/features/features.2/Add_output_0": _entry("104", "OVERLAPPED"),
            },
            "/features/features.3/dw/dw.0/Conv": {
                "/features/features.2/act/Relu_output_0": _entry("104", "OVERLAPPED"),
                "features.3.dw.0.weight": _entry("101"),
                "features.3.dw.0.bias": _entry("101", "PASSIVE"),
                "/features/features.3/dw/dw.1/Relu_output_0": _entry("105"),
            },
            "/features/features.3/pw/pw.0/Conv": {
                "/features/features.3/dw/dw.1/Relu_output_0": _entry("105", "OVERLAPPED"),
                "features.3.pw.0.weight": _entry("101"),
                "features.3.pw.0.bias": _entry("101", "PASSIVE"),
                "/features/features.3/pw/pw.1/Relu_output_0": _entry("103"),
            },
            "/pool/GlobalAveragePool": {
                "/features/features.3/pw/pw.1/Relu_output_0": _entry("103", "OVERLAPPED"),
                "/pool/GlobalAveragePool_output_0": _entry("102"),
            },
            "/fc/Gemm": {
                "/Flatten_output_0": _entry("102", "OVERLAPPED"),
                "fc.weight": _entry("101"),
                "fc.bias": _entry("101", "PASSIVE"),
                "logits": _entry("103"),
            },
        },
        "values": values,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path, expected_scales


# ---------------------------------------------------------------------------
# 1. calib_mode="esp_ppq" and "kl" + freeze_act_scales invariance
# ---------------------------------------------------------------------------


def test_calib_esp_ppq_and_kl_and_freeze_invariance(tmp_path):
    torch.manual_seed(0)
    fused, _ = fuse_model(build_model_from_cfg(TINY_CFG), verify=True)
    xcal = torch.randn(32, 3, 32, 32)
    json_path, exp = _make_mock_esp_ppq_json(tmp_path / "mock_model.json")

    qat_esp = wrap_pot_qat(fused, quantize_aux_ops=True)
    mapping = calibrate_pot_qat(qat_esp, xcal, calib_mode="esp_ppq", esp_ppq_json_path=json_path)
    assert mapping["fallback_count"] == 0
    assert mapping["matched_count"] == mapping["total_observers"]

    named = dict(qat_esp.named_modules())
    assert float(compute_pot_scale(named["features.0.0"].act_max).item()) == pytest.approx(exp["features.0.0"])
    assert float(compute_pot_scale(named["features.2.block.c1.0"].act_max).item()) == pytest.approx(exp["features.2.c1.0"])
    assert float(compute_pot_scale(named["features.2.block.c2.0"].act_max).item()) == pytest.approx(exp["features.2.c2.0"])
    assert float(compute_pot_scale(named["features.2"].main_q.act_max).item()) == pytest.approx(exp["features.2.main"])
    assert float(compute_pot_scale(named["features.2"].out_q.act_max).item()) == pytest.approx(exp["features.2.output"])
    assert float(compute_pot_scale(named["features.3.dw.0"].act_max).item()) == pytest.approx(exp["features.3.dw.0"])
    assert float(compute_pot_scale(named["features.3.pw.0"].act_max).item()) == pytest.approx(exp["features.3.pw.0"])
    assert float(compute_pot_scale(named["pool"].in_q.act_max).item()) == pytest.approx(exp["pool.in"])
    assert float(compute_pot_scale(named["pool"].out_q.act_max).item()) == pytest.approx(exp["pool.out"])
    assert float(compute_pot_scale(named["fc"].act_max).item()) == pytest.approx(exp["fc.in"])
    assert float(compute_pot_scale(named["fc"].out_q.act_max).item()) == pytest.approx(exp["fc.out"])

    # Freeze scales and verify bit-for-bit invariance across train() and eval() with huge inputs.
    for o in iter_pot_observers(qat_esp):
        o.freeze_scales = True
    snap = [o.act_max.clone() for o in iter_pot_observers(qat_esp)]

    qat_esp.train()
    opt = torch.optim.SGD(qat_esp.parameters(), lr=1e-2)
    loss = qat_esp(torch.randn(8, 3, 32, 32) * 50.0).sum()
    opt.zero_grad()
    loss.backward()
    opt.step()

    qat_esp.eval()
    with torch.no_grad():
        qat_esp(torch.randn(8, 3, 32, 32) * 100.0)

    for before, o in zip(snap, iter_pot_observers(qat_esp)):
        assert torch.equal(before, o.act_max)

    # Pure-PyTorch deterministic KL calibration
    qat_kl_1 = wrap_pot_qat(fused, quantize_aux_ops=True)
    qat_kl_2 = wrap_pot_qat(fused, quantize_aux_ops=True)
    res1 = calibrate_pot_qat(qat_kl_1, xcal, calib_mode="kl")
    res2 = calibrate_pot_qat(qat_kl_2, xcal, calib_mode="kl")
    assert res1["matched_count"] == res2["matched_count"] == len(iter_pot_observers(qat_kl_1))
    for o1, o2 in zip(iter_pot_observers(qat_kl_1), iter_pot_observers(qat_kl_2)):
        assert bool(o1.initialized.item())
        assert torch.equal(o1.act_max, o2.act_max)
        sc = float(compute_pot_scale(o1.act_max).item())
        assert float(o1.act_max.item()) == pytest.approx(127.0 * sc)


# ---------------------------------------------------------------------------
# 2. run_pot_qat selects raw over ema when acc_raw > acc_ema and unwraps cleanly
# ---------------------------------------------------------------------------


def test_run_pot_qat_selects_raw_over_ema_and_unwraps_cleanly(monkeypatch):
    torch.manual_seed(0)
    fused, _ = fuse_model(build_model_from_cfg(TINY_CFG), verify=True)
    xtr, ytr, xva, yva = _tiny_data()

    # Eval call order inside run_pot_qat:
    # 0: ep0 -> 0.50
    # 1: ep1 raw -> 0.72 (winner!)
    # 2: ep1 ema -> 0.61
    # 3: ep2 raw -> 0.65
    # 4: ep2 ema -> 0.64
    # 5: unwrapped fp32 verification -> 0.71
    seq = iter([0.50, 0.72, 0.61, 0.65, 0.64, 0.71])
    captured_raw_ep1: dict[str, torch.Tensor] = {}
    call_idx = {"n": 0}

    def fake_eval(model, x, y, bs=512):
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 1:
            captured_raw_ep1["fc_weight"] = model.fc.linear.weight.detach().cpu().clone()
        return next(seq)

    monkeypatch.setattr(quant_hardening, "_eval_acc", fake_eval)

    unwrapped, info = run_pot_qat(
        fused,
        xtr,
        ytr,
        xva,
        yva,
        x_calib=xtr,
        epochs=2,
        bs=16,
        lr=1e-2,
        warmup_epochs=1,
        quantize_aux_ops=True,
        calib_mode="kl",
        freeze_act_scales=True,
        log=lambda m: None,
    )

    assert info["best_branch"] == "raw"
    assert info["best_epoch"] == 1
    assert info["best_fakeq_val"] == pytest.approx(0.72)
    assert info["unwrapped_pytorch_fp32_val"] == pytest.approx(0.71)
    assert torch.allclose(unwrapped.fc.weight.detach().cpu(), captured_raw_ep1["fc_weight"], atol=1e-7)
    assert not any(
        isinstance(m, (PoTQuantAct, PoTQuantPool, PoTQuantResidualBlock, PoTQuantConv2d, PoTQuantLinear))
        for m in unwrapped.modules()
    )
    for m in unwrapped.modules():
        assert len(m._forward_hooks) == 0


# ---------------------------------------------------------------------------
# 3. kure_lambda > 0 pushes Gaussian weights toward target kurtosis 1.8
# ---------------------------------------------------------------------------


def test_kure_loss_pushes_gaussian_weights_toward_target_kurtosis():
    torch.manual_seed(0)
    layer = nn.Conv2d(16, 32, 3, bias=False)
    nn.init.normal_(layer.weight, mean=0.0, std=1.0)
    model = nn.Sequential(layer)

    def _kurt(t: torch.Tensor) -> float:
        w = t.detach().float().reshape(-1)
        c = w - w.mean()
        v = (c * c).mean()
        return float((c.pow(4).mean() / (v * v)).item())

    k_before = _kurt(layer.weight)
    assert k_before > 2.5

    opt = torch.optim.Adam(model.parameters(), lr=5e-2)
    for _ in range(40):
        loss = compute_kure_loss(model, target_kurtosis=1.8)
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
        opt.step()

    k_after = _kurt(layer.weight)
    assert abs(k_after - 1.8) < abs(k_before - 1.8)
    assert k_after < 2.1


# ---------------------------------------------------------------------------
# 4. train_recipe_v2 annealing handoff reloads best_main, uses anneal_lr, promotes best_anneal
# ---------------------------------------------------------------------------


def test_train_recipe_v2_annealing_handoff_and_promotion(tmp_path, monkeypatch):
    xtr, ytr, xva, yva = _tiny_data()
    # 5 epochs total, 2 anneal epochs -> main = ep 1..3, anneal = ep 4..5.
    # Main accuracies: ep1=0.60, ep2=0.70 (best_main), ep3=0.62 (drifted).
    # Anneal accuracies: ep4=0.698 (within anneal_max_drop=0.003 of 0.70), ep5=0.695.
    ema_accs = {1: 0.60, 2: 0.70, 3: 0.62, 4: 0.698, 5: 0.695}
    calls = {"n": 0}

    def fake_eval(model, x, y, bs=512):
        # Called twice per epoch: first for EMA, second for raw.
        ep = (calls["n"] // 2) + 1
        calls["n"] += 1
        return ema_accs[ep]

    monkeypatch.setattr(trainer, "evaluate_torch_acc", fake_eval)

    res = train_recipe_v2(
        cfg=TINY_CFG,
        run_dir=tmp_path,
        run_name="ann",
        xtr=xtr,
        ytr=ytr,
        xva_eval=xva,
        yva_eval=yva,
        epochs=5,
        anneal_epochs=2,
        anneal_lr=5e-3,
        prefer_annealed_checkpoint=True,
        anneal_max_drop=0.003,
        bs=16,
        lr=0.1,
        eta_min=1e-5,
        warmup_epochs=0,
        val_every=1,
        eval_every=1,
        checkpoint_every=5,
        cutout_size=0,
        randaug_prob=0.0,
        log=lambda m: None,
    )

    lrs = {h["epoch"]: h["lr"] for h in res["history"]}
    assert lrs[4] == pytest.approx(anneal_lr_at(0, 2, 5e-3, 1e-5))
    assert lrs[5] == pytest.approx(anneal_lr_at(1, 2, 5e-3, 1e-5))
    assert res["best_main_acc"] == pytest.approx(0.70)
    assert res["best_anneal_acc"] == pytest.approx(0.698)
    assert res["selected_fp32_stage"] == "anneal"
    assert res["best_epoch"] == 4
    assert (tmp_path / "ann.best_main_ema_fp32.pth").is_file()
    assert (tmp_path / "ann.best_anneal_ema_fp32.pth").is_file()

    best_payload = torch.load(tmp_path / "best_fp32.pth", map_location="cpu", weights_only=True)
    anneal_payload = torch.load(tmp_path / "ann.best_anneal_ema_fp32.pth", map_location="cpu", weights_only=True)
    assert best_payload["selected_fp32_stage"] == "anneal"
    for k, v in anneal_payload["state_dict"].items():
        assert torch.equal(best_payload["state_dict"][k], v)


# ---------------------------------------------------------------------------
# 5. colab_runner cache invalidation when QAT/CLE knobs change (reusing FP32)
# ---------------------------------------------------------------------------


def test_colab_runner_invalidates_qat_cache_on_knob_changes_reusing_fp32(tmp_path, monkeypatch):
    xtr, ytr, xva, yva = _tiny_data()
    splits = {"xtr": xtr, "ytr": ytr, "xcal": xtr[:16], "xva_eval": xva, "yva_eval": yva}
    monkeypatch.setattr(colab_runner, "load_gpu_splits", lambda dev: splits)

    eval_calls: list[str] = []

    def fake_eval(onnx_path, json_out, espdl_path=None, **kw):
        eval_calls.append(Path(onnx_path).name)
        if espdl_path is not None:
            Path(espdl_path).write_bytes(b"espdl")
            _make_mock_esp_ppq_json(Path(espdl_path).with_suffix(".json"))
        ev = {
            "modelo": Path(onnx_path).name,
            "acc_int8": 0.65,
            "acc_float": 0.66,
            "drop_fp32_int8_pp": 1.0,
            "pesos_kib": 80.0,
            "pico_activaciones_kib": 20.0,
            "macs": 2800000,
            "macs_m": 2.8,
            "score": 0.053,
            "niveles": ["Bronce", "Plata"],
            "compite": True,
            "clears_bronce_buf": True,
        }
        Path(json_out).write_text(json.dumps(ev), encoding="utf-8")
        return ev

    monkeypatch.setattr(colab_runner, "run_eval_val_subprocess", fake_eval)

    def _rc(**overrides):
        base = dict(
            run_name="cache_t",
            run_dir=tmp_path,
            custom_cfg=TINY_CFG,
            epochs=2,
            anneal_epochs=1,
            bs=16,
            eval_every=1,
            checkpoint_every=2,
            early_stop=False,
            use_teacher=False,
            kd_mode="ce",
            qat_epochs=1,
            qat_calib_mode="kl",
            qat_freeze_act_scales=True,
            run_cle=True,
            allow_short=True,
            device="cpu",
        )
        base.update(overrides)
        return colab_runner.RunConfig.for_spec("custom", **base)

    # First run: trains FP32 + PTQ-0 + QAT
    colab_runner.run_pipeline(_rc(), log=lambda m: None)
    fp32_mtime_0 = (tmp_path / "best_fp32.pth").stat().st_mtime_ns
    assert len(eval_calls) == 2

    # Second run with identical knobs: reuses both PTQ-0 and QAT
    eval_calls.clear()
    colab_runner.run_pipeline(_rc(), log=lambda m: None)
    assert len(eval_calls) == 0

    # Change qat_freeze_act_scales -> re-runs QAT only, reuses FP32 + PTQ-0
    eval_calls.clear()
    colab_runner.run_pipeline(_rc(qat_freeze_act_scales=False), log=lambda m: None)
    assert eval_calls == ["cache_t_qat.onnx"]
    assert (tmp_path / "best_fp32.pth").stat().st_mtime_ns == fp32_mtime_0

    # Change qat_calib_mode -> re-runs QAT only, reuses FP32 + PTQ-0
    eval_calls.clear()
    colab_runner.run_pipeline(_rc(qat_calib_mode="abs_max"), log=lambda m: None)
    assert eval_calls == ["cache_t_qat.onnx"]
    assert (tmp_path / "best_fp32.pth").stat().st_mtime_ns == fp32_mtime_0

    # Change run_cle -> re-runs both PTQ-0 and QAT, still reuses FP32
    eval_calls.clear()
    colab_runner.run_pipeline(_rc(run_cle=False), log=lambda m: None)
    assert eval_calls == ["cache_t_ptq0.onnx", "cache_t_qat.onnx"]
    assert (tmp_path / "best_fp32.pth").stat().st_mtime_ns == fp32_mtime_0


# ---------------------------------------------------------------------------
# 6. diag_qat_transfer smoke test + notebook nbformat & AST validation
# ---------------------------------------------------------------------------


def test_diag_qat_transfer_smoke_on_synthetic_checkpoint(tmp_path):
    torch.manual_seed(0)
    xtr, ytr, xva, yva = _tiny_data()
    splits = {"xtr": xtr, "ytr": ytr, "xcal": xtr[:16], "xva_eval": xva, "yva_eval": yva}

    m = build_model_from_cfg(TINY_CFG)
    sd = m.state_dict()
    torch.save({"cfg": TINY_CFG, "state_dict": sd, "best_epoch": 315}, tmp_path / "best_fp32.pth")
    torch.save({"cfg": TINY_CFG, "epoch": 350, "ema_model": sd, "model": sd}, tmp_path / "demo.checkpoint.pth")

    def fake_eval(onnx_path, json_out, espdl_path=None, error_report=False, **kw):
        if espdl_path is not None:
            Path(espdl_path).write_bytes(b"espdl")
            _make_mock_esp_ppq_json(Path(espdl_path).with_suffix(".json"))
        acc_int8 = 0.63 if "cle0" in Path(onnx_path).name else 0.60
        ev = {
            "modelo": Path(onnx_path).name,
            "acc_float": 0.65,
            "acc_int8": acc_int8,
            "drop_fp32_int8_pp": round(100.0 * (0.65 - acc_int8), 3),
            "pesos_kib": 80.02,
            "score": 0.0535,
            "niveles": ["Bronce", "Plata"],
            "layer_errors": {"/features/features.3/dw/dw.0/Conv": 0.142, "/fc/Gemm": 0.021},
        }
        Path(json_out).write_text(json.dumps(ev), encoding="utf-8")
        return ev

    rep = diag_qat_transfer.run_diagnostic(
        tmp_path,
        run_name="demo",
        eval_fn=fake_eval,
        splits=splits,
        log=lambda m: None,
    )
    assert rep["test_split_used"] is False
    # 3 checkpoints (best_fp32, ckpt_ema, ckpt_raw) x 2 CLE modes = 6 rows
    assert len(rep["ptq0_matrix"]) == 6
    assert rep["recommended_ptq0"]["run_cle"] is False
    assert (tmp_path / "diag_transfer" / "ptq0_matrix.csv").is_file()
    assert (tmp_path / "diag_transfer" / "snr_scale_audit.json").is_file()
    assert (tmp_path / "diag_transfer" / "parity_check.json").is_file()
    assert rep["parity_check"]["best_ptq0"]["pytorch_vs_ort_fp32_pp"] == pytest.approx(0.0, abs=1e-3)


def test_notebook_nbformat_and_ast_validation():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(str(NOTEBOOK), as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) > 0
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.source)
        ast.parse(src, filename=f"{NOTEBOOK.name}#code_cell_{idx}")

    full_text = "\n".join("".join(c.source) for c in nb.cells)
    assert "QAT_CALIB_MODE = \"esp_ppq\"" in full_text
    assert "QAT_FREEZE_ACT_SCALES = True" in full_text
    assert "QAT_LR = 1e-4" in full_text
    assert "QAT_SELF_KD_ALPHA = 0.75" in full_text
    assert "ANNEAL_LR = 5e-3" in full_text
    assert "PREFER_ANNEALED_CHECKPOINT = True" in full_text
    assert "run_qat_ablation_suite" in full_text
    assert "diag_qat_transfer" in full_text
