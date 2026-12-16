"""Phase 4 regression tests: two-tier cache fingerprinting, esp-ppq QAT, annealing handoff, diagnostics, and notebook."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from phase2.models import build_model_from_cfg, fuse_model
from phase4 import colab_runner, diag_qat_transfer, quant_hardening, trainer
from phase4.quant_hardening import (
    PoTQuantAct,
    PoTQuantConv2d,
    PoTQuantLinear,
    PoTQuantPool,
    PoTQuantResidualBlock,
    calibrate_pot_qat_esp_ppq,
    calibrate_pot_qat_kl,
    compute_pot_scale,
    extract_esp_ppq_scales,
    iter_pot_observers,
    run_pot_qat,
    unwrap_pot_qat,
    wrap_pot_qat,
)
from phase4.trainer import train_recipe_v2

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO_ROOT / "notebooks" / "entrenamiento_phase4_colab.ipynb"


def _synth(n: int = 32, n_classes: int = 100, seed: int = 0) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    xtr = torch.randn(n, 3, 32, 32, generator=g)
    ytr = torch.arange(n) % n_classes
    xva = torch.randn(16, 3, 32, 32, generator=g)
    yva = torch.arange(16) % n_classes
    return xtr, ytr, xva, yva


def _small_res_dws_cfg() -> dict:
    return {
        "stem": [8, "conv_s1"],
        "act": "relu",
        "stages": [["basic", 8, 1, 1], ["dws", 16, 1, 2]],
        "head": None,
    }


def _patch_splits_and_eval(monkeypatch, *, xtr, ytr, xva, yva, eval_calls=None, fake_esp_json=True):
    monkeypatch.setattr(
        colab_runner,
        "load_gpu_splits",
        lambda dev=None: {"xtr": xtr, "ytr": ytr, "xcal": xva, "ycal": yva, "xva_eval": xva, "yva_eval": yva},
    )

    def fake_eval(onnx_path, json_out, *, espdl_path=None, device="cpu", n_val=None, **_kw):
        if eval_calls is not None:
            eval_calls.append(Path(onnx_path).name)
        if espdl_path is not None:
            espdl_p = Path(espdl_path)
            espdl_p.write_bytes(b"espdl")
            if fake_esp_json:
                espdl_p.with_suffix(".json").write_text(
                    json.dumps(
                        {
                            "values": {"1": {"scale": 0.015625}, "2": {"scale": 0.03125}},
                            "configs": {
                                "/features/features.0/features.0.0/Conv": {
                                    "features.0.0.weight": {"hash": "1"},
                                    "input": {"hash": "1"},
                                    "output": {"hash": "2"},
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
        payload = {
            "acc_int8": 0.65 if "qat" in str(onnx_path) else 0.63,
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
        Path(json_out).write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(colab_runner, "run_eval_val_subprocess", fake_eval)


# ---------------------------------------------------------------------------
# 1, 2, 3. Stale Phase 3 cache rejection, two-tier fingerprinting, force_rerun_post
# ---------------------------------------------------------------------------


def test_stale_phase3_summary_rejected_by_can_skip_completed(tmp_path):
    rc = colab_runner.RunConfig.for_spec(
        "EXP-01-c3_96",
        run_name="exp01_c3_96_long350",
        run_dir=tmp_path,
        epochs=350,
    )
    summary_p = tmp_path / f"{rc.run_name}_summary.json"
    onnx_p = tmp_path / f"{rc.run_name}.onnx"
    onnx_p.write_bytes(b"fake-onnx")
    # Legacy Phase 3 summary matching exp_spec + epochs, without pipeline_version / post_fingerprint
    summary_p.write_text(
        json.dumps(
            {
                "run_name": rc.run_name,
                "exp_spec": rc.exp_spec,
                "source_fp32_epochs": 350,
                "git_sha": "bae483a",
                "winner": "qat",
                "val_int8": 0.6190,
                "ptq0_val_int8": 0.5987,
                "score": 0.05346,
            }
        ),
        encoding="utf-8",
    )

    skip = colab_runner.can_skip_completed(rc, summary_p, onnx_p, reanudar="auto", force_rerun_post=False)
    ok, reason = colab_runner.check_completed_cache(rc, summary_p, onnx_p, reanudar="auto", force_rerun_post=False)
    assert skip is False
    assert ok is False
    assert "pipeline_version" in reason or "bae483a" in reason


def test_two_tier_fingerprints_and_force_rerun_post(tmp_path, monkeypatch):
    base = colab_runner.RunConfig.for_spec(
        "custom",
        run_name="r",
        run_dir=tmp_path,
        custom_cfg=_small_res_dws_cfg(),
        epochs=2,
        anneal_epochs=1,
        bs=16,
        warmup_epochs=0,
        qat_epochs=1,
        use_teacher=False,
        early_stop=False,
        checkpoint_every=1,
        eval_every=1,
        allow_short=True,
        device="cpu",
    )
    base_fp32 = base.fp32_fingerprint()
    base_post = base.post_fingerprint("abc123", git_sha="1111111")

    for kwargs in (
        {"run_cle": False},
        {"qat_lr": 1e-4},
        {"qat_freeze_act_scales": False},
        {"qat_calib_mode": "kl"},
        {"qat_self_kd_alpha": 0.85},
        {"kure_lambda": 1e-3},
    ):
        alt = colab_runner.RunConfig.for_spec(
            "custom",
            run_name="r",
            run_dir=tmp_path,
            custom_cfg=_small_res_dws_cfg(),
            epochs=2,
            anneal_epochs=1,
            bs=16,
            warmup_epochs=0,
            qat_epochs=1,
            use_teacher=False,
            early_stop=False,
            checkpoint_every=1,
            eval_every=1,
            allow_short=True,
            device="cpu",
            **kwargs,
        )
        assert alt.fp32_fingerprint() == base_fp32
        assert alt.post_fingerprint("abc123", git_sha="1111111") != base_post

    assert base.post_fingerprint("abc123", git_sha="2222222") != base_post

    # End-to-end cache invalidation on RunConfig change + force_rerun_post=True, reusing FP32
    xtr, ytr, xva, yva = _synth(32)
    eval_calls: list[str] = []
    _patch_splits_and_eval(monkeypatch, xtr=xtr, ytr=ytr, xva=xva, yva=yva, eval_calls=eval_calls)

    fp32_calls = 0
    orig_train = colab_runner.train_recipe_v2

    def spy_train(*args, **kwargs):
        nonlocal fp32_calls
        if not (tmp_path / "best_fp32.pth").is_file():
            fp32_calls += 1
        return orig_train(*args, **kwargs)

    monkeypatch.setattr(colab_runner, "train_recipe_v2", spy_train)
    res1 = colab_runner.run_pipeline(base, log=lambda m: None)
    assert fp32_calls == 1
    assert len(eval_calls) == 3

    summary_p = tmp_path / "r_summary.json"
    onnx_p = tmp_path / "r.onnx"
    assert colab_runner.can_skip_completed(base, summary_p, onnx_p, reanudar="auto", force_rerun_post=False) is True
    assert colab_runner.can_skip_completed(base, summary_p, onnx_p, reanudar="auto", force_rerun_post=True) is False

    # Changing qat_lr invalidates summary cache and regenerates PTQ-0 + QAT without re-training FP32
    eval_calls.clear()
    changed = colab_runner.RunConfig.for_spec(
        "custom",
        run_name="r",
        run_dir=tmp_path,
        custom_cfg=_small_res_dws_cfg(),
        epochs=2,
        anneal_epochs=1,
        bs=16,
        warmup_epochs=0,
        qat_epochs=1,
        qat_lr=1e-4,
        use_teacher=False,
        early_stop=False,
        checkpoint_every=1,
        eval_every=1,
        allow_short=True,
        device="cpu",
    )
    assert colab_runner.can_skip_completed(changed, summary_p, onnx_p, reanudar="auto") is False
    res2 = colab_runner.run_pipeline(changed, log=lambda m: None)
    assert fp32_calls == 1
    assert len(eval_calls) == 3
    assert res2["summary"]["post_fingerprint"] != res1["summary"]["post_fingerprint"]

    # force_rerun_post=True forces PTQ-0 + QAT regeneration even with identical config
    eval_calls.clear()
    forced = colab_runner.RunConfig.for_spec(
        "custom",
        run_name="r",
        run_dir=tmp_path,
        custom_cfg=_small_res_dws_cfg(),
        epochs=2,
        anneal_epochs=1,
        bs=16,
        warmup_epochs=0,
        qat_epochs=1,
        qat_lr=1e-4,
        use_teacher=False,
        early_stop=False,
        checkpoint_every=1,
        eval_every=1,
        allow_short=True,
        force_rerun_post=True,
        device="cpu",
    )
    colab_runner.run_pipeline(forced, log=lambda m: None)
    assert fp32_calls == 1
    assert len(eval_calls) == 3


# ---------------------------------------------------------------------------
# 4. esp_ppq & KL calibration + freeze_act_scales=True invariance
# ---------------------------------------------------------------------------


def test_esp_ppq_and_kl_calibration_and_frozen_scales(tmp_path, monkeypatch):
    cfg = _small_res_dws_cfg()
    torch.manual_seed(0)
    fused, _ = fuse_model(build_model_from_cfg(cfg), verify=False)
    xtr, ytr, xva, yva = _synth(16)

    mock_json = tmp_path / "mock_esp.json"
    mock_json.write_text(
        json.dumps(
            {
                "values": {
                    "10": {"scale": 0.015625},
                    "11": {"scale": 0.03125},
                    "12": {"scale": 0.0625},
                    "13": {"scale": 0.125},
                    "14": {"scale": 0.25},
                    "15": {"scale": 0.0078125},
                },
                "configs": {
                    "/features/features.0/features.0.0/Conv": {
                        "features.0.0.weight": {"hash": "10"},
                        "input": {"hash": "10"},
                        "output": {"hash": "11"},
                    },
                    "/features/features.1/Add": {
                        "input_0": {"dominator": "11"},
                        "input_1": {"dominator": "12"},
                        "output": {"dominator": "13"},
                    },
                    "/features/features.1/Relu": {
                        "input": {"hash": "13"},
                        "output": {"hash": "13"},
                    },
                    "/pool/GlobalAveragePool": {
                        "input": {"hash": "14"},
                        "output": {"hash": "15"},
                    },
                    "/fc/Gemm": {
                        "fc.weight": {"hash": "15"},
                        "input": {"hash": "15"},
                        "output": {"hash": "12"},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    scales_map = extract_esp_ppq_scales(mock_json)
    assert scales_map["module_in_scales"]["features.0.0"] == 0.015625
    assert scales_map["add_scales"]["features.1"] == (0.03125, 0.0625, 0.125)
    assert scales_map["pool_scales"]["pool"] == (0.25, 0.0078125)
    assert scales_map["linear_out_scales"]["fc"] == 0.0625

    q_esp = wrap_pot_qat(fused, quantize_aux_ops=True)
    matched = calibrate_pot_qat_esp_ppq(q_esp, xva, esp_ppq_json_path=mock_json, bs=8)
    assert matched >= 6
    mods = dict(q_esp.named_modules())
    assert float(compute_pot_scale(mods["features.0.0"].act_max).item()) == pytest.approx(0.015625)
    assert float(compute_pot_scale(mods["features.1"].main_q.act_max).item()) == pytest.approx(0.03125)
    assert float(compute_pot_scale(mods["features.1"].skip_q.act_max).item()) == pytest.approx(0.0625)
    assert float(compute_pot_scale(mods["features.1"].out_q.act_max).item()) == pytest.approx(0.125)
    assert float(compute_pot_scale(mods["pool"].in_q.act_max).item()) == pytest.approx(0.25)
    assert float(compute_pot_scale(mods["pool"].out_q.act_max).item()) == pytest.approx(0.0078125)
    assert float(compute_pot_scale(mods["fc"].out_q.act_max).item()) == pytest.approx(0.0625)

    q_kl = wrap_pot_qat(fused, quantize_aux_ops=True)
    calibrate_pot_qat_kl(q_kl, xva, bs=8)
    for o in iter_pot_observers(q_kl):
        assert bool(o.initialized.item()) is True
        sc = float(compute_pot_scale(o.act_max).item())
        assert sc > 0.0 and torch.isfinite(o.act_max).all()

    # Assert freeze_act_scales=True keeps every observer act_max bit-for-bit identical during run_pot_qat
    captured_before: list[tuple[str, torch.Tensor]] = []
    captured_after: list[tuple[str, torch.Tensor]] = []
    real_unwrap = quant_hardening.unwrap_pot_qat

    def spy_unwrap(m):
        for n, mod in m.named_modules():
            if hasattr(mod, "act_max"):
                captured_after.append((n, mod.act_max.detach().clone()))
        return real_unwrap(m)

    real_wrap = quant_hardening.wrap_pot_qat

    def spy_wrap(m, **kw):
        wm = real_wrap(m, **kw)
        return wm

    orig_eval_acc = quant_hardening._eval_acc
    ep_seen = 0

    def spy_eval_acc(m, x, y, bs=512):
        nonlocal ep_seen
        if ep_seen == 0 and not captured_before:
            for n, mod in m.named_modules():
                if hasattr(mod, "act_max"):
                    captured_before.append((n, mod.act_max.detach().clone()))
        ep_seen += 1
        return orig_eval_acc(m, x, y, bs=bs)

    monkeypatch.setattr(quant_hardening, "unwrap_pot_qat", spy_unwrap)
    monkeypatch.setattr(quant_hardening, "wrap_pot_qat", spy_wrap)
    monkeypatch.setattr(quant_hardening, "_eval_acc", spy_eval_acc)

    run_pot_qat(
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
        calib_mode="esp_ppq",
        esp_ppq_json_path=mock_json,
        log=lambda m: None,
    )
    assert len(captured_before) > 0 and len(captured_before) == len(captured_after)
    for (n0, t0), (n1, t1) in zip(captured_before, captured_after):
        assert n0 == n1
        assert torch.equal(t0, t1), f"act_max mutated under freeze_act_scales=True on {n0}"


# ---------------------------------------------------------------------------
# 5. max(raw, ema) QAT checkpoint selection, KURE, and clean unwrap
# ---------------------------------------------------------------------------


def test_max_raw_ema_kure_and_clean_unwrap(monkeypatch):
    cfg = _small_res_dws_cfg()
    torch.manual_seed(1)
    fused, _ = fuse_model(build_model_from_cfg(cfg), verify=False)
    xtr, ytr, xva, yva = _synth(16)

    # First test real KURE + KL + aux ops + clean unwrap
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
        kure_lambda=1e-3,
        qat_select_best_mode="max_raw_ema",
        log=lambda m: None,
    )
    assert info["best_branch"] in {"ep0", "raw", "ema"}
    assert info["kure_lambda"] == pytest.approx(1e-3)
    assert all(torch.isfinite(torch.tensor(h["train_loss"])) for h in info["history"] if h["train_loss"] is not None)
    for mod in unwrapped.modules():
        assert not isinstance(mod, (PoTQuantAct, PoTQuantPool, PoTQuantResidualBlock, PoTQuantConv2d, PoTQuantLinear))
        assert len(mod._forward_hooks) == 0

    # Force raw > ema > ep0 at ep 1 and verify best_branch == "raw" + exact state restored
    seq = iter([0.20, 0.85, 0.40, 0.30, 0.30, 0.81])
    monkeypatch.setattr(quant_hardening, "_eval_acc", lambda m, x, y, bs=512: next(seq))
    unwrapped2, info2 = run_pot_qat(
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
        qat_select_best_mode="max_raw_ema",
        log=lambda m: None,
    )
    assert info2["best_branch"] == "raw"
    assert info2["best_epoch"] == 1
    assert info2["best_qat_val_acc"] == pytest.approx(0.85)
    assert isinstance(unwrapped2, nn.Module)


# ---------------------------------------------------------------------------
# 6. Annealing handoff in phase4/trainer.py
# ---------------------------------------------------------------------------


def test_annealing_handoff_reloads_best_main_and_honors_max_drop(tmp_path, monkeypatch):
    cfg = {"stem": [8, "conv_s1"], "act": "relu", "stages": [["dws", 16, 1, 2]], "head": None}
    xtr, ytr, xva, yva = _synth(24)

    def _run(run_dir: Path, anneal_accs: list[float]):
        # eval order per epoch: (ema, raw) for ep 1..4
        vals = iter([0.55, 0.50, 0.48, 0.45, anneal_accs[0], 0.40, anneal_accs[1], 0.40])
        monkeypatch.setattr(trainer, "evaluate_torch_acc", lambda m, x, y: next(vals))
        msgs: list[str] = []
        res = train_recipe_v2(
            cfg=cfg,
            run_dir=run_dir,
            run_name="ann",
            xtr=xtr,
            ytr=ytr,
            xva_eval=xva,
            yva_eval=yva,
            epochs=4,
            anneal_epochs=2,
            anneal_lr=5e-3,
            prefer_annealed_checkpoint=True,
            anneal_max_drop=0.003,
            bs=12,
            lr=0.1,
            warmup_epochs=1,
            eta_min=1e-5,
            eval_every=1,
            checkpoint_every=1,
            early_stop=False,
            resume=False,
            log=msgs.append,
        )
        return res, msgs

    # Case A: anneal within max_drop (0.548 >= 0.55 - 0.003 = 0.547) -> promote anneal
    res_a, msgs_a = _run(tmp_path / "case_a", [0.540, 0.548])
    assert any("reloaded best_main@1" in m for m in msgs_a)
    assert res_a["history"][2]["lr"] == pytest.approx(5e-3)
    assert res_a["history"][3]["lr"] == pytest.approx(1e-5)
    assert res_a["selected_fp32_stage"] == "anneal"
    assert res_a["best_epoch"] == 4
    assert res_a["best_val_fp32"] == pytest.approx(0.548)

    # Case B: anneal drops below max_drop (0.540 < 0.547) -> keep main
    res_b, _ = _run(tmp_path / "case_b", [0.535, 0.540])
    assert res_b["selected_fp32_stage"] == "main"
    assert res_b["best_epoch"] == 1
    assert res_b["best_val_fp32"] == pytest.approx(0.55)


# ---------------------------------------------------------------------------
# 7. Notebook checks & Diag/Ablation smoke test
# ---------------------------------------------------------------------------


def test_phase4_notebook_structure_ast_and_section11():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(str(NOTEBOOK), as_version=4)
    nbformat.validate(nb)

    emoji_re = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    by_id = {c.get("id"): c for c in nb.cells}
    for idx, c in enumerate(nb.cells):
        src = c.source
        assert not emoji_re.search(src), f"Emoji found in cell {idx} {c.get('id')}"
        if c["cell_type"] == "code":
            ast.parse(src)
            assert c.get("outputs", []) == [], f"Cleared outputs expected in cell {c.get('id')}"
            assert c.get("execution_count") is None
            assert "phase2.colab_runner" not in src
            assert "phase3" not in src

    sec5 = by_id["sec-5-config-code"]["source"]
    for flag in (
        'QAT_CALIB_MODE = "esp_ppq"',
        "QAT_FREEZE_ACT_SCALES = True",
        "QAT_LR = 5e-5",
        "QAT_SELF_KD_ALPHA = 0.80",
        "KURE_LAMBDA = 0.0",
        "FORCE_RERUN_POST = False",
        "FORCE_RETRAIN_FP32 = False",
    ):
        assert flag in sec5

    sec8 = by_id["sec-8-train-code"]["source"]
    assert "can_skip_completed" in sec8
    assert "check_completed_cache" in sec8

    sec11 = by_id["sec-11-diag-ablation-code"]["source"]
    assert "RUN_DIAG_TRANSFER = False" in sec11
    assert "RUN_QAT_ABLATIONS = False" in sec11
    assert "diag_qat_transfer.run_diag_qat_transfer" in sec11
    assert "colab_runner.run_qat_ablation_suite" in sec11


def test_diag_and_qat_ablation_suite_smoke(tmp_path, monkeypatch):
    cfg = _small_res_dws_cfg()
    torch.manual_seed(0)
    m = build_model_from_cfg(cfg)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state_dict": m.state_dict(), "best_epoch": 12}, run_dir / "best_fp32.pth")

    xtr, ytr, xva, yva = _synth(24)
    _patch_splits_and_eval(monkeypatch, xtr=xtr, ytr=ytr, xva=xva, yva=yva)
    monkeypatch.setattr(diag_qat_transfer, "load_train_val_uint8", lambda: {"train": (torch.zeros(16, 3, 32, 32, dtype=torch.uint8), torch.zeros(16, dtype=torch.long)), "val": (torch.zeros(528, 3, 32, 32, dtype=torch.uint8), torch.zeros(528, dtype=torch.long))})

    def fake_diag_eval(onnx_path, json_out, *, espdl_path=None, device="cpu", n_val=None, **_kw):
        p = Path(espdl_path) if espdl_path is not None else Path(json_out).with_suffix(".espdl")
        p.write_bytes(b"espdl")
        p.with_suffix(".json").write_text(
            json.dumps({"values": {"1": {"scale": 0.015625}}, "configs": {"/features/features.0/features.0.0/Conv": {"features.0.0.weight": {"hash": "1"}, "input": {"hash": "1"}, "output": {"hash": "1"}}}}),
            encoding="utf-8",
        )
        res = {"acc_int8": 0.62, "acc_float": 0.64, "drop_fp32_int8_pp": 2.0, "pesos_kib": 79.0, "pico_activaciones_kib": 18.0, "macs_m": 2.8, "score": 0.053}
        Path(json_out).write_text(json.dumps(res), encoding="utf-8")
        return res

    monkeypatch.setattr(diag_qat_transfer, "run_eval_val_subprocess", fake_diag_eval)
    monkeypatch.setattr(diag_qat_transfer, "evaluate_on_val", lambda *a, **kw: {"layer_errors": {"/features/features.0/features.0.0/Conv": 0.02}})
    monkeypatch.setattr(diag_qat_transfer.evaluar, "accuracy_float", lambda *a, **kw: 0.64)

    rc = colab_runner.RunConfig.for_spec(
        "custom",
        run_name="smoke",
        run_dir=run_dir,
        custom_cfg=cfg,
        epochs=2,
        anneal_epochs=1,
        bs=12,
        qat_epochs=1,
        warmup_epochs=0,
        allow_short=True,
        eval_n_val=16,
        device="cpu",
    )
    out = colab_runner.run_qat_ablation_suite(rc, variants=["QAT-A", "QAT-B", "QAT-C"], log=lambda msg: None)
    assert len(out["variants"]) == 3
    assert [v["variant"] for v in out["variants"]] == ["QAT-A", "QAT-B", "QAT-C"]
    assert (run_dir / "diag_transfer" / "diag_summary.json").is_file()
    assert (run_dir / "diag_transfer" / "diag_ptq0_table.csv").is_file()
    assert (run_dir / "qat_ablation" / "qat_ablation_summary.json").is_file()
    assert (run_dir / "qat_ablation" / "qat_ablation_summary.csv").is_file()
