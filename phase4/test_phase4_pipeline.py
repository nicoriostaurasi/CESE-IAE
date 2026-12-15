"""Deterministic CPU regression tests for Phase 4 PoT-QAT parity, unwrap equivalence, and cache fingerprints.

Can be executed via `pytest phase4/test_phase4_pipeline.py` or
`PYTHONHASHSEED=0 PYTHONUTF8=1 python -m phase4.test_phase4_pipeline`.
Strictly complies with Rule 1 (never reads the CIFAR-100 `test` split).
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

try:
    import pytest
except ImportError:  # pragma: no cover - allows standalone `python -m phase4.test_phase4_pipeline`
    pytest = None

import json
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for _p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import evaluar
from phase2.models import build_model_from_cfg, export_onnx_safe, fuse_model
from phase4 import colab_runner, quant_hardening
from phase4.quant_hardening import (
    PoTQuantAct,
    PoTQuantConv2d,
    PoTQuantLinear,
    PoTQuantPool,
    PoTQuantResidualBlock,
    apply_cle_auto,
    calibrate_pot_qat_esp_ppq,
    compute_pot_scale_esp_ppq,
    run_pot_qat,
    unwrap_pot_qat,
    wrap_pot_qat,
)

EXPECTED_DB14855_FP32_FINGERPRINT = "820dac8467db8bfafa28a9f02ee73728086f0011c17268a21781d789ada740d6"


def _parametrize(argname: str, values: list[Any]):
    if pytest is not None:
        return pytest.mark.parametrize(argname, values)
    return lambda fn: fn


def _dws_maxpool_cfg() -> dict[str, Any]:
    return {
        "stem": [8, "conv_s1_maxpool"],
        "act": "relu",
        "stages": [
            ["qarep", 12, 1, 1],
            ["dws", 16, 1, 2],
            ["dws", 24, 1, 2, {"se": False}],
        ],
        "head": None,
    }


def _basic_res_cfg() -> dict[str, Any]:
    return {
        "stem": [8, "conv_s1"],
        "act": "relu",
        "stages": [
            ["basic", 8, 1, 1],
            ["basic", 16, 1, 2],
        ],
        "head": None,
    }


def _synth(n: int = 32, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 32, 32, generator=g)
    y = torch.randint(0, 100, (n,), generator=g)
    return x, y


@_parametrize("cfg_fn", [_dws_maxpool_cfg, _basic_res_cfg])
def test_epoch0_esp_ppq_bit_exact_parity_and_guardrail(cfg_fn, tmp_path):
    """Epoch-0 FakeQ initialized from esp-ppq matches TorchExecutor logits and enforces parity guardrail."""
    try:
        from esp_ppq.executor import TorchExecutor
    except ImportError as exc:
        if pytest is not None:
            pytest.skip(f"esp_ppq unavailable: {exc}")
        raise

    evaluar.fijar_hashseed()
    torch.manual_seed(42)
    raw = build_model_from_cfg(cfg_fn())
    # Give non-zero biases and boundary-sensitive weights to stress 20-bit bias + 127.5 divisor parity.
    with torch.no_grad():
        for mod in raw.modules():
            if isinstance(mod, nn.Conv2d):
                mod.weight.mul_(1.5)
            elif isinstance(mod, nn.BatchNorm2d):
                mod.bias.normal_(0.0, 0.4)
                mod.running_mean.normal_(0.0, 0.2)
            elif isinstance(mod, nn.Linear):
                mod.bias.normal_(0.0, 0.5)

    fused, _ = fuse_model(raw, verify=True, tol=1e-5)
    cle_m, _, _ = apply_cle_auto(fused, tol=1e-5)
    x_cal, _ = _synth(64, seed=11)
    x_ev, y_ev = _synth(32, seed=29)

    onnx_p = tmp_path / "m.onnx"
    espdl_p = tmp_path / "m.espdl"
    export_onnx_safe(cle_m, onnx_p)
    calib = [x_cal[i : i + 32] for i in range(0, len(x_cal), 32)]
    with evaluar.silencio(True):
        graph = evaluar.cuantizar(onnx_p, espdl_p, calib, "cpu")
    esp_json = espdl_p.with_suffix(".json")

    ex = TorchExecutor(graph=graph, device="cpu")
    ppq_logits = ex.forward(inputs=x_ev)[0]
    acc_ppq = float((ppq_logits.argmax(1) == y_ev).float().mean().item())

    qat_m = wrap_pot_qat(cle_m, quantize_aux_ops=True)
    matched = calibrate_pot_qat_esp_ppq(qat_m, x_cal, esp_ppq_json_path=esp_json)
    assert matched > 0
    qat_m.eval()
    with torch.no_grad():
        fq_logits = qat_m(x_ev)

    max_diff = float((fq_logits - ppq_logits).abs().max().item())
    top1_agree = float((fq_logits.argmax(1) == ppq_logits.argmax(1)).float().mean().item())
    assert max_diff < 1e-4, f"Expected bit-exact FakeQ vs esp-ppq parity, got max_diff={max_diff}"
    assert top1_agree == 1.0

    # Weight scale uses divisor=127.5 with ceiling guard so boundary weight stays exact.
    boundary_w = torch.tensor(127.2 * 0.015625)
    b_scale = float(compute_pot_scale_esp_ppq(boundary_w, divisor=127.5).item())
    assert math.isclose(b_scale, 0.015625, rel_tol=1e-6)

    # Guardrail passes when PTQ-0 matches FakeQ Epoch 0, and fails in strict mode when mismatch > 1.5 pp.
    xtr, ytr = _synth(16, seed=3)
    _, info_ok = run_pot_qat(
        cle_m,
        xtr,
        ytr,
        x_ev,
        y_ev,
        x_calib=x_cal,
        epochs=1,
        bs=16,
        warmup_epochs=0,
        quantize_aux_ops=True,
        calib_mode="esp_ppq",
        esp_ppq_json_path=esp_json,
        ptq0_int8_acc=acc_ppq,
        strict_ep0_parity=True,
        log=lambda _m: None,
    )
    assert info_ok["ep0_parity_ok"] is True
    assert abs(info_ok["ep0_parity_delta_pp"]) <= 1.5

    raised = False
    try:
        run_pot_qat(
            cle_m,
            xtr,
            ytr,
            x_ev,
            y_ev,
            x_calib=x_cal,
            epochs=1,
            bs=16,
            warmup_epochs=0,
            quantize_aux_ops=True,
            calib_mode="esp_ppq",
            esp_ppq_json_path=esp_json,
            ptq0_int8_acc=max(0.0, acc_ppq - 0.10),
            strict_ep0_parity=True,
            log=lambda _m: None,
        )
    except RuntimeError as exc:
        if "parity mismatch" in str(exc):
            raised = True
    assert raised, "Expected RuntimeError on strict Epoch-0 parity mismatch > 1.5 pp"


def test_unwrap_pot_qat_exact_equivalence_and_stage2_ep0_floor(monkeypatch):
    """Unwrap preserves exact weights, and two-stage Stage-2 best=ep0 restores untouched Epoch-0 weights."""
    torch.manual_seed(0)
    fused, _ = fuse_model(build_model_from_cfg(_basic_res_cfg()), verify=False)
    xtr, ytr = _synth(16, seed=5)
    xva, yva = _synth(16, seed=13)
    orig_sd = {k: v.detach().cpu().clone() for k, v in fused.state_dict().items()}

    wrapped = wrap_pot_qat(fused, quantize_aux_ops=True)
    plain = unwrap_pot_qat(wrapped)
    for mod in plain.modules():
        assert not isinstance(mod, (PoTQuantAct, PoTQuantPool, PoTQuantResidualBlock, PoTQuantConv2d, PoTQuantLinear))
        assert len(mod._forward_hooks) == 0
    for k, v in orig_sd.items():
        assert torch.equal(plain.state_dict()[k], v)

    # Simulate Bug B: Stage 1 degrades accuracy so acc_s2_ep0 < acc_ep0 and Stage 2 never improves.
    call_idx = {"n": 0}
    orig_eval = quant_hardening._eval_acc

    def fake_eval_acc(model, x, y, bs=512):
        call_idx["n"] += 1
        n = call_idx["n"]
        if n == 1:
            return 0.70  # Epoch 0 FakeQ on untouched weights
        if n in (2, 3):
            return 0.65  # Stage 1 degrades model
        if n == 4:
            return 0.62  # Recalibrated Stage-2 ep0 < Epoch-0 floor 0.70
        if n <= 6:
            return 0.60  # Stage-2 training epochs < 0.70
        return orig_eval(model, x, y, bs=bs)

    monkeypatch.setattr(quant_hardening, "_eval_acc", fake_eval_acc)

    with tempfile.TemporaryDirectory() as tmp:
        jpath = Path(tmp) / "recalib.json"
        jpath.write_text(json.dumps({"configs": {}, "values": {}}), encoding="utf-8")

        def ok_recalib_cb(_s1_mod: nn.Module) -> Path:
            return jpath

        monkeypatch.setattr(
            quant_hardening,
            "apply_esp_ppq_scales",
            lambda qm, _sm: len(quant_hardening.iter_pot_observers(qm)),
        )
        unwrapped, info = run_pot_qat(
            fused,
            xtr,
            ytr,
            xva,
            yva,
            x_calib=xva,
            epochs=1,
            bs=8,
            lr=1e-3,
            warmup_epochs=0,
            quantize_aux_ops=True,
            calib_mode="abs_max",
            stage1_unfrozen_epochs=1,
            stage1_lr=1e-3,
            recalibrate_callback=ok_recalib_cb,
            log=lambda _m: None,
        )

    assert info["best_epoch"] == 0
    assert info["best_branch"] == "ep0"
    assert info["floor_preserved"] is True
    assert str(next(unwrapped.parameters()).device) == "cpu"
    for k, v in orig_sd.items():
        assert torch.equal(unwrapped.state_dict()[k], v), f"Stage-1 corruption leaked into {k}!"


def test_fp32_fingerprint_stable_vs_db14855_and_post_fingerprint_updates(tmp_path):
    """Exact fp32_fingerprint match for exp01_c3_96_p4_long350 guarantees Colab Drive FP32 reuse."""
    rc_base = colab_runner.RunConfig.for_spec(
        "EXP-01-c3_96",
        run_name="exp01_c3_96_p4_long350",
        run_dir=tmp_path,
        epochs=350,
        anneal_epochs=15,
        anneal_lr=5e-3,
        prefer_annealed_checkpoint=False,
        anneal_max_drop=0.003,
        bs=128,
        lr=0.20,
        wd=3e-4,
        wd_dw_mult=0.10,
        wd_fc_mult=2.0,
        warmup_epochs=5,
        eta_min=1e-5,
        ema_decay=0.999,
        use_sgdr=False,
        seed=42,
        padding_mode="reflect",
        cutout_size=8,
        cutmix_prob=0.35,
        cutmix_alpha=0.5,
        trivial_aug=True,
        trivial_aug_prob=0.5,
        use_teacher=True,
        kd_mode="dkd",
        alpha=0.55,
        T=2.9,
        dkd_beta=2.2,
    )
    assert rc_base.fp32_fingerprint() == EXPECTED_DB14855_FP32_FINGERPRINT
    assert rc_base.qat_lr == 5e-5
    assert rc_base.qat_self_kd_alpha == 0.80
    assert rc_base.kure_lambda == 0.0
    assert rc_base.qat_act_overflow_lambda == 0.0
    assert rc_base.qat_stage1_unfrozen_epochs == 0

    post_base = rc_base.post_fingerprint("deadbeef", git_sha="db14855")
    for override in (
        {"qat_lr": 1e-4},
        {"qat_self_kd_alpha": 0.75},
        {"qat_stage1_unfrozen_epochs": 5},
        {"qat_act_overflow_lambda": 1e-3},
        {"run_cle": False},
    ):
        rc_alt = colab_runner.RunConfig.for_spec(
            "EXP-01-c3_96",
            run_name="exp01_c3_96_p4_long350",
            run_dir=tmp_path,
            epochs=350,
            anneal_epochs=15,
            anneal_lr=5e-3,
            prefer_annealed_checkpoint=False,
            anneal_max_drop=0.003,
            bs=128,
            lr=0.20,
            wd=3e-4,
            wd_dw_mult=0.10,
            wd_fc_mult=2.0,
            warmup_epochs=5,
            eta_min=1e-5,
            ema_decay=0.999,
            use_sgdr=False,
            seed=42,
            padding_mode="reflect",
            cutout_size=8,
            cutmix_prob=0.35,
            cutmix_alpha=0.5,
            trivial_aug=True,
            trivial_aug_prob=0.5,
            use_teacher=True,
            kd_mode="dkd",
            alpha=0.55,
            T=2.9,
            dkd_beta=2.2,
            **override,
        )
        assert rc_alt.fp32_fingerprint() == EXPECTED_DB14855_FP32_FINGERPRINT
        assert rc_alt.post_fingerprint("deadbeef", git_sha="db14855") != post_base


def test_promotion_syncs_stale_eval_json_and_records_end_to_end_drop(tmp_path, monkeypatch):
    """Promotion overwrites stale {name}.eval.json and logs end_to_end_quant_drop_pp in summary."""
    cfg = _basic_res_cfg()
    torch.manual_seed(0)
    model = build_model_from_cfg(cfg)
    name = "promo_test"
    best_ema_p = tmp_path / f"{name}.best_ema_fp32.pth"
    best_p = tmp_path / "best_fp32.pth"
    for p in (best_ema_p, best_p):
        torch.save({"cfg": cfg, "state_dict": model.state_dict(), "best_epoch": 10}, p)

    xtr, ytr = _synth(16, seed=1)
    xcal, _ = _synth(16, seed=2)
    xva, yva = _synth(16, seed=3)
    monkeypatch.setattr(
        colab_runner,
        "load_gpu_splits",
        lambda dev: {"xtr": xtr, "ytr": ytr, "xcal": xcal, "xva_eval": xva, "yva_eval": yva},
    )
    monkeypatch.setattr(
        colab_runner,
        "train_recipe_v2",
        lambda **_kw: {
            "best_pth": best_p,
            "best_ema_pth": best_ema_p,
            "best_val_fp32": 0.6593,
            "best_epoch": 344,
            "selected_fp32_stage": "anneal",
            "best_main_acc": 0.6571,
            "best_main_epoch": 315,
            "best_anneal_acc": 0.6593,
            "best_anneal_epoch": 344,
            "fp32_fingerprint": "fp_dummy",
            "early_stopped": False,
            "stop_epoch": None,
            "anneal_start_epoch": 335,
            "history": [],
        },
    )

    scores = {"ptq0": 0.6368, "qat": 0.6546}

    def fake_eval(onnx_path, json_out, *, espdl_path=None, device="cpu", n_val=None, **_kw):
        stem = Path(onnx_path).stem
        acc_i = scores["qat"] if stem.endswith("_qat") else scores["ptq0"]
        if espdl_path is not None:
            ep = Path(espdl_path)
            ep.write_bytes(f"espdl-{stem}".encode())
            ep.with_suffix(".json").write_text(
                json.dumps({"inputs": {"x": {"scale": 0.015625}}}), encoding="utf-8"
            )
        payload = {
            "modelo": Path(onnx_path).name,
            "acc_int8": acc_i,
            "acc_float": 0.6586,
            "drop_fp32_int8_pp": round((0.6586 - acc_i) * 100.0, 3),
            "pesos_kib": 80.02,
            "pico_activaciones_kib": 20.0,
            "macs": 2842000,
            "macs_m": 2.842,
            "score": 0.05346,
            "niveles": ["Bronce", "Plata"],
            "compite": True,
            "clears_bronce_buf": True,
        }
        Path(json_out).write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(colab_runner, "run_eval_val_subprocess", fake_eval)

    rc = colab_runner.RunConfig.for_spec(
        "custom",
        run_name=name,
        run_dir=tmp_path,
        custom_cfg=cfg,
        epochs=2,
        anneal_epochs=1,
        bs=16,
        warmup_epochs=0,
        qat_epochs=1,
        use_teacher=False,
        early_stop=False,
        allow_short=True,
        device="cpu",
    )

    # Pre-seed stale ablation metadata that must be overwritten when QAT wins.
    stale_eval = tmp_path / f"{name}.eval.json"
    stale_eval.write_text(json.dumps({"modelo": f"{name}_QAT-G.onnx", "acc_int8": 0.6542}), encoding="utf-8")

    res_qat = colab_runner.run_pipeline(rc, log=lambda _m: None)
    assert res_qat["summary"]["winner"] == "qat"
    assert res_qat["summary"]["quant_drop_pp"] == round((0.6586 - 0.6546) * 100.0, 3)
    assert res_qat["summary"]["end_to_end_quant_drop_pp"] == round((0.6593 - 0.6546) * 100.0, 3)
    ev_after_qat = json.loads(stale_eval.read_text(encoding="utf-8"))
    assert ev_after_qat["modelo"] == f"{name}.onnx"
    assert ev_after_qat["promoted_from_modelo"] == f"{name}_qat.onnx"
    assert ev_after_qat["promoted_winner"] == "qat"
    assert ev_after_qat["acc_int8"] == 0.6546

    # When PTQ-0 wins, stale {name}.eval.json must update to ptq0.
    scores["ptq0"] = 0.6400
    scores["qat"] = 0.6350
    rc_ptq = colab_runner.RunConfig.for_spec(
        "custom",
        run_name=name,
        run_dir=tmp_path,
        custom_cfg=cfg,
        epochs=2,
        anneal_epochs=1,
        bs=16,
        warmup_epochs=0,
        qat_epochs=1,
        use_teacher=False,
        early_stop=False,
        force_rerun_post=True,
        allow_short=True,
        device="cpu",
    )
    res_ptq = colab_runner.run_pipeline(rc_ptq, log=lambda _m: None)
    assert res_ptq["summary"]["winner"] == "ptq0"
    assert res_ptq["summary"]["end_to_end_quant_drop_pp"] == round((0.6593 - 0.6400) * 100.0, 3)
    ev_after_ptq = json.loads(stale_eval.read_text(encoding="utf-8"))
    assert ev_after_ptq["modelo"] == f"{name}.onnx"
    assert ev_after_ptq["promoted_from_modelo"] == f"{name}_ptq0.onnx"
    assert ev_after_ptq["promoted_winner"] == "ptq0"
    assert ev_after_ptq["acc_int8"] == 0.6400

    # Ablation promotion also syncs {name}.eval.json and end_to_end_quant_drop_pp.
    ab_onnx = tmp_path / f"{name}_QAT-G.onnx"
    ab_espdl = tmp_path / f"{name}_QAT-G.espdl"
    ab_eval = tmp_path / f"{name}_QAT-G.eval.json"
    ab_onnx.write_bytes(b"onnx-ab")
    ab_espdl.write_bytes(b"espdl-ab")
    ab_espdl.with_suffix(".json").write_text(json.dumps({"inputs": {"x": {"scale": 0.015625}}}), encoding="utf-8")
    ab_eval.write_text(
        json.dumps(
            {
                "modelo": ab_onnx.name,
                "acc_int8": 0.6550,
                "acc_float": 0.6580,
                "drop_fp32_int8_pp": 0.30,
                "pesos_kib": 80.02,
                "pico_activaciones_kib": 20.0,
                "macs": 2842000,
                "macs_m": 2.842,
                "score": 0.05346,
                "niveles": ["Bronce", "Plata"],
                "compite": True,
                "clears_bronce_buf": True,
            }
        ),
        encoding="utf-8",
    )
    promoted, msg = colab_runner._promote_winning_ablation(
        rc,
        tmp_path,
        {
            "variant": "QAT-G",
            "val_int8": 0.6550,
            "input_scale": 0.015625,
            "competition_gate_ok": True,
            "run_cle": True,
            "two_stage": False,
            "onnx_path": str(ab_onnx),
            "espdl_path": str(ab_espdl),
            "eval_json_path": str(ab_eval),
        },
    )
    assert promoted is True, msg
    ev_after_ab = json.loads(stale_eval.read_text(encoding="utf-8"))
    assert ev_after_ab["modelo"] == f"{name}.onnx"
    assert ev_after_ab["promoted_from_modelo"] == f"{name}_QAT-G.onnx"
    assert ev_after_ab["promoted_winner"] == "ablation:QAT-G"
    assert ev_after_ab["acc_int8"] == 0.6550
    sum_after_ab = json.loads((tmp_path / f"{name}_summary.json").read_text(encoding="utf-8"))
    assert sum_after_ab["end_to_end_quant_drop_pp"] == round((0.6593 - 0.6550) * 100.0, 3)


def test_qat_determinism_flags_and_bit_identical_cpu_runs():
    """configure_deterministic_mode enforces flags and run_pot_qat yields bit-identical CPU runs."""
    torch.manual_seed(123)
    fused, _ = fuse_model(build_model_from_cfg(_dws_maxpool_cfg()), verify=False)
    xtr, ytr = _synth(32, seed=11)
    xva, yva = _synth(16, seed=19)

    m1, info1 = run_pot_qat(
        fused,
        xtr,
        ytr,
        xva,
        yva,
        x_calib=xva,
        epochs=2,
        bs=16,
        lr=5e-5,
        warmup_epochs=1,
        seed=42,
        quantize_aux_ops=True,
        freeze_act_scales=True,
        calib_mode="abs_max",
        log=lambda _m: None,
    )
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
    assert torch.are_deterministic_algorithms_enabled() is True
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"

    m2, info2 = run_pot_qat(
        fused,
        xtr,
        ytr,
        xva,
        yva,
        x_calib=xva,
        epochs=2,
        bs=16,
        lr=5e-5,
        warmup_epochs=1,
        seed=42,
        quantize_aux_ops=True,
        freeze_act_scales=True,
        calib_mode="abs_max",
        log=lambda _m: None,
    )
    assert info1["determinism"] == info2["determinism"]
    assert info1["history"] == info2["history"]
    sd1, sd2 = m1.state_dict(), m2.state_dict()
    assert sd1.keys() == sd2.keys()
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k]), f"Non-deterministic tensor drift in {k}"


def test_dual_ptq0_selects_main_over_overannealed_checkpoint(tmp_path, monkeypatch):
    """When anneal improves FP32 slightly but collapses PTQ-0 vs main, dual PTQ-0 selects main."""
    cfg = _basic_res_cfg()
    name = "dual_ptq0"
    torch.manual_seed(0)
    m_main = build_model_from_cfg(cfg)
    m_anneal = build_model_from_cfg(cfg)
    with torch.no_grad():
        m_anneal.load_state_dict(m_main.state_dict())
        m_main.fc.bias.fill_(0.0)
        m_anneal.fc.bias.fill_(0.75)

    main_ema_p = tmp_path / f"{name}.best_main_ema_fp32.pth"
    anneal_ema_p = tmp_path / f"{name}.best_anneal_ema_fp32.pth"
    best_ema_p = tmp_path / f"{name}.best_ema_fp32.pth"
    best_p = tmp_path / "best_fp32.pth"
    torch.save(
        {
            "cfg": cfg,
            "state_dict": m_main.state_dict(),
            "best_ema_acc": 0.6430,
            "best_epoch": 337,
            "selected_fp32_stage": "main",
        },
        main_ema_p,
    )
    torch.save(
        {
            "cfg": cfg,
            "state_dict": m_anneal.state_dict(),
            "best_ema_acc": 0.6451,
            "best_epoch": 350,
            "selected_fp32_stage": "anneal",
        },
        anneal_ema_p,
    )
    # Initial best_ema_fp32 mimics trainer choosing anneal on raw FP32 (+0.21 pp over main).
    for p in (best_ema_p, best_p):
        torch.save(
            {
                "cfg": cfg,
                "state_dict": m_anneal.state_dict(),
                "best_ema_acc": 0.6451,
                "best_epoch": 350,
                "selected_fp32_stage": "anneal",
            },
            p,
        )

    xtr, ytr = _synth(16, seed=1)
    xcal, _ = _synth(16, seed=2)
    xva, yva = _synth(16, seed=3)
    monkeypatch.setattr(
        colab_runner,
        "load_gpu_splits",
        lambda dev: {"xtr": xtr, "ytr": ytr, "xcal": xcal, "xva_eval": xva, "yva_eval": yva},
    )
    monkeypatch.setattr(
        colab_runner,
        "train_recipe_v2",
        lambda **_kw: {
            "best_pth": best_p,
            "best_ema_pth": best_ema_p,
            "best_main_ema_pth": main_ema_p,
            "best_anneal_ema_pth": anneal_ema_p,
            "best_val_fp32": 0.6451,
            "best_epoch": 350,
            "selected_fp32_stage": "anneal",
            "best_main_acc": 0.6430,
            "best_main_epoch": 337,
            "best_anneal_acc": 0.6451,
            "best_anneal_epoch": 350,
            "fp32_fingerprint": "fp_dummy",
            "early_stopped": False,
            "stop_epoch": None,
            "anneal_start_epoch": 341,
            "history": [],
        },
    )

    eval_stems: list[str] = []

    def fake_eval(onnx_path, json_out, *, espdl_path=None, device="cpu", n_val=None, **_kw):
        stem = Path(onnx_path).stem
        eval_stems.append(stem)
        if stem.endswith("_ptq0_main"):
            acc_i, acc_f = 0.6300, 0.6430
        elif stem.endswith("_ptq0_anneal"):
            acc_i, acc_f = 0.5394, 0.6451
        else:
            acc_i, acc_f = 0.6480, 0.6410
        if espdl_path is not None:
            ep = Path(espdl_path)
            ep.write_bytes(f"espdl-{stem}".encode())
            ep.with_suffix(".json").write_text(
                json.dumps({"inputs": {"x": {"scale": 0.015625}}}), encoding="utf-8"
            )
        payload = {
            "modelo": Path(onnx_path).name,
            "acc_int8": acc_i,
            "acc_float": acc_f,
            "drop_fp32_int8_pp": round((acc_f - acc_i) * 100.0, 3),
            "pesos_kib": 70.87,
            "pico_activaciones_kib": 20.0,
            "macs": 2447000,
            "macs_m": 2.447,
            "score": 0.0471,
            "niveles": ["Bronce", "Plata"],
            "compite": True,
            "clears_bronce_buf": True,
        }
        Path(json_out).write_text(json.dumps(payload), encoding="utf-8")
        return payload

    seen_qat_fc_bias_means: list[float] = []
    real_qat = quant_hardening.run_pot_qat

    def spy_qat(fused_fp32, *args, **kwargs):
        seen_qat_fc_bias_means.append(float(fused_fp32.fc.bias.detach().mean().item()))
        return real_qat(fused_fp32, *args, **kwargs)

    monkeypatch.setattr(colab_runner, "run_eval_val_subprocess", fake_eval)
    monkeypatch.setattr(colab_runner, "run_pot_qat", spy_qat)

    rc = colab_runner.RunConfig.for_spec(
        "custom",
        run_name=name,
        run_dir=tmp_path,
        custom_cfg=cfg,
        epochs=2,
        anneal_epochs=1,
        prefer_annealed_checkpoint=False,
        bs=16,
        warmup_epochs=0,
        qat_epochs=1,
        use_teacher=False,
        early_stop=False,
        allow_short=True,
        device="cpu",
    )
    res = colab_runner.run_pipeline(rc, log=lambda _m: None)
    s = res["summary"]
    assert eval_stems == [f"{name}_ptq0_main", f"{name}_ptq0_anneal", f"{name}_qat"]
    assert s["fp32_selection_criterion"] == "max_ptq0_int8"
    assert s["selected_fp32_stage"] == "main"
    assert math.isclose(s["fp32_best_ema_val"], 0.6430, rel_tol=1e-6, abs_tol=1e-6)
    assert s["fp32_best_epoch"] == 337
    assert math.isclose(s["ptq0_main_val_int8"], 0.6300, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(s["ptq0_anneal_val_int8"], 0.5394, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(s["ptq0_val_int8"], 0.6300, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(s["val_int8"], 0.6480, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(
        s["end_to_end_quant_drop_pp"], round((0.6430 - 0.6480) * 100.0, 3), rel_tol=1e-6, abs_tol=1e-6
    )
    # Verify QAT received `main` (fc.bias=0.0) rather than `anneal` (fc.bias=0.75).
    assert len(seen_qat_fc_bias_means) == 1 and abs(seen_qat_fc_bias_means[0]) < 1e-6
    # Verify resume cache hits cleanly with synced {name}.best_ema_fp32.pth!
    assert colab_runner.can_skip_completed(rc, tmp_path / f"{name}_summary.json", tmp_path / f"{name}.onnx") is True

    eval_stems.clear()
    seen_qat_fc_bias_means.clear()
    res2 = colab_runner.run_pipeline(rc, log=lambda _m: None)
    assert eval_stems == []
    assert seen_qat_fc_bias_means == []
    assert res2["summary"]["selected_fp32_stage"] == "main"


def test_stage2_compressed_presets_pass_preflight():
    """All Stage-2-compressed presets pass static preflight and meet Plata/Bronce structural limits."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for preset in (
            "EXP-01-c2_64_c3_88",
            "EXP-01-c2_64_c3_92",
            "EXP-01-c2_64_c3_96",
            "EXP-01-c2_76_c3_84",
            "EXP-01-c2_72_c3_88",
        ):
            rc = colab_runner.RunConfig.for_spec(preset, run_name=preset, run_dir=tmp_p)
            rep = colab_runner.run_preflight(rc, work_dir=tmp_p / preset)
            assert rep["n_clip"] == 0
            assert rep["n_bn"] == 0
            assert rep["peak_ram_kib"] <= 24.0
            assert rep["rapido_returncode"] == 0
            assert "Bronce" in rep["tiers_structural"]
            assert "Plata" in rep["tiers_structural"]


class _MiniMonkeyPatch:
    def __init__(self) -> None:
        self._undo: list[tuple[Any, str, Any]] = []

    def setattr(self, obj: Any, name: str, val: Any) -> None:
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, val)

    def undo(self) -> None:
        for obj, name, orig in reversed(self._undo):
            setattr(obj, name, orig)


def _run_standalone() -> int:
    passed = 0
    cases: list[tuple[str, Any]] = []
    for cfg_fn in (_dws_maxpool_cfg, _basic_res_cfg):
        def _fn(c=cfg_fn):
            with tempfile.TemporaryDirectory() as tmp:
                test_epoch0_esp_ppq_bit_exact_parity_and_guardrail(c, Path(tmp))
        cases.append((f"test_epoch0_esp_ppq_bit_exact_parity_and_guardrail[{cfg_fn.__name__}]", _fn))

    def _fn_unwrap():
        mp = _MiniMonkeyPatch()
        try:
            test_unwrap_pot_qat_exact_equivalence_and_stage2_ep0_floor(mp)
        finally:
            mp.undo()

    def _fn_fp():
        with tempfile.TemporaryDirectory() as tmp:
            test_fp32_fingerprint_stable_vs_db14855_and_post_fingerprint_updates(Path(tmp))

    def _fn_promo():
        mp = _MiniMonkeyPatch()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                test_promotion_syncs_stale_eval_json_and_records_end_to_end_drop(Path(tmp), mp)
        finally:
            mp.undo()

    def _fn_dual():
        mp = _MiniMonkeyPatch()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                test_dual_ptq0_selects_main_over_overannealed_checkpoint(Path(tmp), mp)
        finally:
            mp.undo()

    cases.append(("test_unwrap_pot_qat_exact_equivalence_and_stage2_ep0_floor", _fn_unwrap))
    cases.append(("test_fp32_fingerprint_stable_vs_db14855_and_post_fingerprint_updates", _fn_fp))
    cases.append(("test_promotion_syncs_stale_eval_json_and_records_end_to_end_drop", _fn_promo))
    cases.append(("test_qat_determinism_flags_and_bit_identical_cpu_runs", test_qat_determinism_flags_and_bit_identical_cpu_runs))
    cases.append(("test_dual_ptq0_selects_main_over_overannealed_checkpoint", _fn_dual))
    cases.append(("test_stage2_compressed_presets_pass_preflight", test_stage2_compressed_presets_pass_preflight))

    for name, fn in cases:
        try:
            fn()
            passed += 1
            print(f"[PASS] {name}")
        except Exception:  # noqa: BLE001
            print(f"[FAIL] {name}")
            traceback.print_exc()
            return 1
    print(f"All {passed}/{len(cases)} phase4 pipeline checks PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(_run_standalone())
