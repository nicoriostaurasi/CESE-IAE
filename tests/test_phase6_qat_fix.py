"""Offline CPU regression tests for Phase 6 fusion, post-CLE PoT-QAT v3 parity, REANCHOR, and RNG resume."""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "referencias"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import evaluar
from phase2.models import export_onnx_safe
from phase2.quant_hardening import apply_cle_auto
from phase4.trainer import capture_rng_state
from phase5.quant_hardening import quiet_esp_ppq_io
from phase6 import distill_trainer, models, qat_v3, runner


def _stress_bn_scales(net: models.Phase6StudentNet, seed: int = 123) -> None:
    """Applies extreme BN running_var / weight / bias ratios to stress numerical folding precision."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for mod in net.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.running_mean.uniform_(-2.0, 2.0, generator=g)
                mod.running_var.uniform_(1e-4, 2.0, generator=g)
                mod.weight.uniform_(-3.0, 3.0, generator=g)
                mod.bias.uniform_(-1.0, 1.0, generator=g)
            elif isinstance(mod, nn.Conv2d):
                mod.weight.mul_(1.5)


def test_fp64_multibranch_fusion_p6_a2_and_p6_b1_with_extreme_bn_scales() -> None:
    """Verifies float64 algebraic branch+BN folding and strict CPU float32 verification on P6-A2 and P6-B1."""
    for cand in ("P6-A2", "P6-B1"):
        torch.manual_seed(42)
        net = models.Phase6StudentNet(models.PHASE6_CANDIDATES[cand]).eval()

        # 1. Default init must satisfy tight < 1e-5 diff
        exp_default = net.fuse_for_export(verify=True, tol=1e-5)
        abs_64, rel_64 = models.verify_algebraic_fusion_fp64(net)
        assert rel_64 < 1e-10, f"{cand} default rel_diff={rel_64:.3e}"
        assert abs_64 < 1e-10

        # 2. Extreme BN scale ratios (simulating trained checkpoints)
        _stress_bn_scales(net, seed=77)
        abs_stress_64, rel_stress_64 = models.verify_algebraic_fusion_fp64(net)
        assert rel_stress_64 < 1e-10, f"{cand} stressed fp64 rel_diff={rel_stress_64:.3e}"

        qat_net = net.fuse_for_qat(verify=True, tol=1e-4, rel_tol=1e-4)
        exp_direct = net.fuse_for_export(verify=True, tol=1e-4, rel_tol=1e-4)
        exp_via_qat = qat_net.fuse_for_export(verify=True, tol=1e-4, rel_tol=1e-4)

        g_in = torch.Generator(device="cpu").manual_seed(0)
        x = torch.randn(4, 3, 32, 32, generator=g_in)
        with torch.no_grad():
            y_raw = net(x)
            y_dir = exp_direct(x)
            y_qat = exp_via_qat(x)
        scale = max(float(y_raw.abs().max().item()), 1.0)
        assert float((y_raw - y_dir).abs().max().item()) / scale < 1e-4
        assert float((y_raw - y_qat).abs().max().item()) / scale < 1e-4

        # 3. Verify perturbation is caught loudly (no silent bypass)
        perturbed = copy.deepcopy(exp_default)
        with torch.no_grad():
            perturbed.fc.weight.add_(0.25)
        with pytest.raises(AssertionError, match="Fusion verification failed"):
            models._verify_equivalence(net, perturbed, tol=1e-4, rel_tol=1e-4)


def test_post_cle_pot_qat_v3_epoch0_parity_and_guard_p6_b1(tmp_path: Path) -> None:
    """Verifies post-CLE PoT-QAT v3 Epoch-0 parity vs CPU esp-ppq and fail-fast guard on corrupted scales."""
    torch.manual_seed(42)
    net = models.Phase6StudentNet(models.PHASE6_CANDIDATES["P6-B1"]).eval()
    exp_fused = net.fuse_for_export(verify=True, tol=1e-4)
    exp_cle, cle_pairs, cle_diff = apply_cle_auto(copy.deepcopy(exp_fused), tol=1e-4)
    assert cle_pairs == 11
    assert cle_diff < 1e-4

    ox_p = tmp_path / "p6b1_cle.onnx"
    esp_p = tmp_path / "p6b1_cle.espdl"
    export_onnx_safe(exp_cle, ox_p)
    onnx.save(evaluar.simplificar(onnx.load(str(ox_p))), str(ox_p))

    g = torch.Generator(device="cpu").manual_seed(11)
    x_calib = torch.randn(32, 3, 32, 32, generator=g)
    calib_batches = [x_calib[i : i + 16] for i in range(0, len(x_calib), 16)]
    with evaluar.silencio(True):
        with quiet_esp_ppq_io():
            graph = evaluar.cuantizar(ox_p, esp_p, calib_batches, "cpu")

    scale_json = esp_p.with_suffix(".json")
    safety = qat_v3.check_espdl_exponent_safety(scale_json)
    assert safety["safe"] is True
    assert safety["n_ops_checked"] > 0
    assert safety["violations"] == []

    # Compute exact CPU esp-ppq PTQ-0 accuracy on a fixed synthetic val batch
    from esp_ppq.executor import TorchExecutor

    x_tr = torch.randn(16, 3, 32, 32, generator=g)
    y_tr = torch.randint(0, 100, (16,), generator=g)
    x_va = torch.randn(32, 3, 32, 32, generator=g)
    y_va = torch.randint(0, 100, (32,), generator=g)
    ppq_logits = TorchExecutor(graph, device="cpu").forward(x_va)[0]
    ptq0_cle_acc = float((ppq_logits.argmax(1) == y_va).float().mean().item())

    # 1. Exact Epoch-0 parity & clean 1-epoch post-CLE run
    cands, info = qat_v3.run_post_cle_pot_qat_v3(
        exp_cle,
        x_tr,
        y_tr,
        x_va,
        y_va,
        anchor_json=scale_json,
        ptq0_cle_val=ptq0_cle_acc,
        epochs=1,
        bs=8,
        lr=5e-5,
        self_kd_alpha=0.80,
        kure_lambda=0.0,
        parity_max_delta=0.015,
        top_k=1,
        device="cpu",
        log=lambda _m: None,
    )
    assert info["matched_ops"] == info["expected_ops"] == 16
    assert abs(info["epoch0_fakeq_val"] - ptq0_cle_acc) <= 1e-4
    assert abs(info["parity_delta_pp"]) <= 0.01
    assert len(cands) == 1

    # 2. Corrupt scales/baseline so fail-fast parity guard MUST trigger before Epoch 1
    bad_ptq0 = 0.0 if ptq0_cle_acc > 0.2 else 0.75
    with pytest.raises(RuntimeError, match="Epoch-0 FakeQ parity check FAILED"):
        qat_v3.run_post_cle_pot_qat_v3(
            exp_cle,
            x_tr,
            y_tr,
            x_va,
            y_va,
            anchor_json=scale_json,
            ptq0_cle_val=bad_ptq0,
            epochs=1,
            bs=8,
            parity_max_delta=0.015,
            device="cpu",
            log=lambda _m: None,
        )


def test_safe_np_state_from_dict_and_restore_rng_state() -> None:
    """Verifies CUDA-like tensor.numpy() failures cannot break checkpoint RNG restoration."""

    class _FakeCudaTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> "_FakeCudaTensor":
            return self

        def cpu(self) -> torch.Tensor:
            return torch.from_numpy(self._arr.copy())

        def numpy(self) -> np.ndarray:
            raise TypeError("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.")

    np.random.seed(123)
    st = distill_trainer.safe_np_state_from_dict(
        {
            "alg": "MT19937",
            "keys": _FakeCudaTensor(np.array([1, 2, 3, 4], dtype=np.int64)),
            "pos": 0,
            "has_gauss": 0,
            "cached": 0.0,
        }
    )
    assert st[0] == "MT19937"
    assert st[1].dtype == np.uint32
    assert st[1].tolist() == [1, 2, 3, 4]

    # Full round-trip RNG capture -> simulate CUDA keys -> restore determinism
    g_src = torch.Generator(device="cpu").manual_seed(77)
    np_src = np.random.RandomState(88)
    _ = torch.rand(3, generator=g_src)
    _ = np_src.rand(3)
    snap = capture_rng_state(g_src, np_src, "cpu")
    snap["numpy"]["keys"] = _FakeCudaTensor(snap["numpy"]["keys"].numpy())
    snap["aug_numpy"]["keys"] = _FakeCudaTensor(snap["aug_numpy"]["keys"].numpy())

    exp_torch = torch.rand(5, generator=g_src)
    exp_np = np_src.rand(5)

    g_dst = torch.Generator(device="cpu")
    np_dst = np.random.RandomState(0)
    distill_trainer.safe_restore_rng_state(snap, g_dst, np_dst, "cpu")

    assert torch.allclose(torch.rand(5, generator=g_dst), exp_torch)
    assert np.allclose(np_dst.rand(5), exp_np)


def test_reanchor_trigger_and_force_rerun_qat_skips_fp32_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies REANCHOR Pass 2 trigger + winner promotion and cached-FP32 FORCE_RERUN_QAT skip."""
    torch.manual_seed(0)
    cfg = models.PHASE6_CANDIDATES["P6-A1"]
    base_student = models.Phase6StudentNet(cfg).eval()
    run_dir = tmp_path / "phase6_push"
    c_dir = run_dir / "long_runs" / "P6-B1"
    c_dir.mkdir(parents=True, exist_ok=True)
    b1_cfg = models.PHASE6_CANDIDATES["P6-B1"]
    b1_net = models.Phase6StudentNet(b1_cfg).eval()

    # Save cached main and anneal FP32 checkpoints without training history
    torch.save({"state_dict": b1_net.state_dict(), "best_val_ema": 0.641}, c_dir / "p6_p6_b1.best_main_ema.pth")
    torch.save({"state_dict": b1_net.state_dict(), "best_val_ema": 0.645}, c_dir / "p6_p6_b1.best_annealed_ema.pth")

    # Ensure train_student_distill is NEVER called under force_rerun_qat=True
    def _forbid_train(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("FP32 training must NOT be invoked when force_rerun_qat=True and checkpoints exist!")

    monkeypatch.setattr(runner, "train_student_distill", _forbid_train)

    captured_calls: list[dict[str, Any]] = []

    def _fake_ptq_qat(student, teacher_model, rdir, run_name, *args: Any, **kwargs: Any) -> dict[str, Any]:
        captured_calls.append({"run_name": run_name, "stages": sorted(kwargs["fp32_candidates"].keys()), **kwargs})
        ox = Path(rdir) / f"{run_name}.onnx"
        ox.write_bytes(b"mock")
        return {
            "run_name": run_name,
            "winner": "PoT-QAT REANCHOR (ep10_ema)",
            "val_int8": 0.648,
            "score": 0.0464,
            "bronce_upgrade_gate_ok": True,
            "final_onnx": str(ox),
            "candidates": [],
        }

    monkeypatch.setattr(runner, "run_phase6_ptq_and_qat_v3", _fake_ptq_qat)

    x_tr = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8)
    y_tr = torch.randint(0, 100, (16,))
    x_va = torch.randint(0, 256, (528, 3, 32, 32), dtype=torch.uint8)
    y_va = torch.randint(0, 100, (528,))

    res = runner.run_long_and_qat(
        None,
        ["P6-B1"],
        run_dir,
        x_tr,
        y_tr,
        x_va,
        y_va,
        force_rerun_qat=True,
        qat_lr=5e-5,
        self_kd_alpha=0.80,
        kure_lambda_qat=0.0,
        enable_reanchor=True,
        reanchor_epochs=20,
        reanchor_lr=3e-5,
        log=lambda _m: None,
    )
    assert res["best_candidate"] == "P6-B1"
    assert len(captured_calls) == 1
    assert captured_calls[0]["stages"] == ["anneal", "main"]
    assert captured_calls[0]["qat_lr"] == pytest.approx(5e-5)
    assert captured_calls[0]["kure_lambda"] == pytest.approx(0.0)

    # Now test REANCHOR trigger + promotion inside run_phase6_ptq_and_qat_v3 directly
    q_dir = tmp_path / "reanchor_unit"
    q_dir.mkdir(parents=True, exist_ok=True)
    dummy_cle = base_student.fuse_for_export(verify=False)
    monkeypatch.setattr(qat_v3, "apply_cle_auto", lambda mod, tol=1e-4: (mod, 5, 1e-6))

    def _fake_eval_and_record(model, *, label, slug, rdir, run_name, eval_n_val, extra=None):
        del model, eval_n_val
        rdir_p = Path(rdir)
        ox = rdir_p / f"{run_name}_{slug}.onnx"
        esp = rdir_p / f"{run_name}_{slug}.espdl"
        js = rdir_p / f"{run_name}_{slug}.json"
        evp = rdir_p / f"{run_name}_{slug}.eval.json"
        ox.write_bytes(slug.encode("utf-8"))
        esp.write_bytes(slug.encode("utf-8"))
        js.write_text(json.dumps({"slug": slug}), encoding="utf-8")
        evp.write_text(json.dumps({"slug": slug}), encoding="utf-8")
        acc_map = {
            "ptq0_cle_main": (0.575, 0.640),
            "ptq0_cle_anneal": (0.584, 0.645),
            "qat_v3_ep5_ema": (0.601, 0.610),
            "qat_reanchor_ep8_ema": (0.649, 0.615),
        }
        acc_i8, acc_fp = acc_map[slug]
        row = {
            "label": label,
            "slug": slug,
            "onnx_path": str(ox),
            "espdl_path": str(esp),
            "eval_path": str(evp),
            "json_path": str(js),
            "acc_int8": acc_i8,
            "acc_float": acc_fp,
            "drop_pp": round((acc_fp - acc_i8) * 100.0, 3),
            "pesos_bytes": 62800,
            "espdl_kib": 61.33,
            "peak_sram_kib": 30.0,
            "macs": 3_557_000,
            "macs_m": 3.557,
            "score": 0.04647,
            "niveles": ["Bronce", "Plata"],
            "compite": True,
            "input_scale": 0.015625,
            "espdl_exponent_safe": True,
            "espdl_exponent_violations": [],
        }
        if extra:
            row.update(extra)
        return row

    post_calls: list[dict[str, Any]] = []

    def _fake_post_cle(exp_cle, *args: Any, **kwargs: Any):
        post_calls.append({"stage_label": kwargs["stage_label"], "anchor_json": Path(kwargs["anchor_json"]).name, "lr": kwargs["lr"]})
        if kwargs["stage_label"] == "pass1":
            return ([{"tag": "ep5_ema", "epoch": 5, "branch": "ema", "fakeq_val": 0.630, "unwrapped_fp32_val": 0.610, "model": dummy_cle}], {"parity_delta_pp": 0.0, "history": []})
        return ([{"tag": "ep8_ema", "epoch": 8, "branch": "ema", "fakeq_val": 0.648, "unwrapped_fp32_val": 0.615, "model": dummy_cle}], {"parity_delta_pp": -1.1, "history": []})

    def _fake_diff(p_a: Path, p_b: Path) -> dict[str, Any]:
        # Force 2 shifts between ptq0_cle_anneal and pass1, and 0 shifts during reanchor
        if p_a.name.endswith("ptq0_cle_anneal.json") and p_b.name.endswith("qat_v3_ep5_ema.json"):
            return {"total_shifts": 2}
        if p_a.name.endswith("qat_v3_ep5_ema.json") and p_b.name.endswith("qat_reanchor_ep8_ema.json"):
            return {"total_shifts": 0}
        return {"total_shifts": 0}

    monkeypatch.setattr(qat_v3, "_eval_and_record_cpu_candidate", _fake_eval_and_record)
    monkeypatch.setattr(qat_v3, "run_post_cle_pot_qat_v3", _fake_post_cle)
    monkeypatch.setattr(qat_v3, "diff_esp_ppq_scale_tables", _fake_diff)

    out_sum = qat_v3.run_phase6_ptq_and_qat_v3(
        base_student,
        None,
        q_dir,
        "p6_b1_unit",
        x_tr,
        y_tr,
        x_va,
        y_va,
        fp32_candidates={"main": base_student, "anneal": base_student},
        enable_reanchor=True,
        reanchor_epochs=20,
        reanchor_lr=3e-5,
        device="cpu",
        log=lambda _m: None,
    )
    assert out_sum["selected_fp32_stage"] == "anneal"
    assert out_sum["reanchor_triggered"] is True
    assert len(post_calls) == 2
    assert post_calls[0]["stage_label"] == "pass1"
    assert post_calls[0]["anchor_json"] == "p6_b1_unit_ptq0_cle_anneal.json"
    assert post_calls[1]["stage_label"] == "reanchor"
    assert post_calls[1]["anchor_json"] == "p6_b1_unit_qat_v3_ep5_ema.json"
    assert post_calls[1]["lr"] == pytest.approx(3e-5)
    assert out_sum["winner_slug"] == "qat_reanchor_ep8_ema"
    assert out_sum["val_int8"] == pytest.approx(0.649)
    assert out_sum["bronce_upgrade_gate_ok"] is True


def test_phase6_files_have_no_emojis() -> None:
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    for rel in (
        "phase6/models.py",
        "phase6/distill_trainer.py",
        "phase6/teacher.py",
        "phase6/qat_v3.py",
        "phase6/runner.py",
        "notebooks/phase6_final_push_colab.ipynb",
        "tests/test_phase6_qat_fix.py",
    ):
        assert not emoji_re.findall((REPO_ROOT / rel).read_text(encoding="utf-8")), f"Emoji found in {rel}"
