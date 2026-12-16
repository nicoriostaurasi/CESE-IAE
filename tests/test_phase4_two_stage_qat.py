"""Deterministic CPU tests for Phase 4 two-stage QAT, CLE=False variants, gate schema, and safe promotion."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from phase2.models import build_model_from_cfg, fuse_model
from phase4 import colab_runner, diag_qat_transfer, quant_hardening
from phase4.quant_hardening import (
    PoTQuantAct,
    PoTQuantConv2d,
    PoTQuantLinear,
    PoTQuantPool,
    PoTQuantResidualBlock,
    compute_pot_scale,
    iter_pot_observers,
    run_pot_qat,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO_ROOT / "notebooks" / "entrenamiento_phase4_colab.ipynb"


def _res_dws_cfg() -> dict:
    return {
        "stem": [8, "conv_s1"],
        "act": "relu",
        "stages": [["basic", 8, 1, 1], ["dws", 16, 1, 2]],
        "head": None,
    }


def _synth(n: int = 16, seed: int = 7) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(seed)
    xtr = torch.randn(n, 3, 32, 32, generator=g)
    ytr = torch.arange(n) % 100
    xva = torch.randn(12, 3, 32, 32, generator=g)
    yva = torch.arange(12) % 100
    return xtr, ytr, xva, yva


def _write_full_mock_esp_json(path: Path, *, s_conv: float = 0.015625, s_add_out: float = 0.125, s_fc_out: float = 0.0625) -> Path:
    payload = {
        "values": {
            "10": {"scale": s_conv},
            "11": {"scale": 0.03125},
            "12": {"scale": 0.0625},
            "13": {"scale": s_add_out},
            "14": {"scale": 0.25},
            "15": {"scale": 0.0078125},
            "16": {"scale": s_fc_out},
        },
        "configs": {
            "/features/features.0/features.0.0/Conv": {
                "features.0.0.weight": {"hash": "10"},
                "input": {"hash": "10"},
                "output": {"hash": "11"},
            },
            "/features/features.1/c1/c1.0/Conv": {
                "features.1.c1.0.weight": {"hash": "11"},
                "input": {"hash": "11"},
                "output": {"hash": "11"},
            },
            "/features/features.1/c2/c2.0/Conv": {
                "features.1.c2.0.weight": {"hash": "11"},
                "input": {"hash": "11"},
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
            "/features/features.2/dw/dw.0/Conv": {
                "features.2.dw.0.weight": {"hash": "13"},
                "input": {"hash": "13"},
                "output": {"hash": "13"},
            },
            "/features/features.2/pw/pw.0/Conv": {
                "features.2.pw.0.weight": {"hash": "13"},
                "input": {"hash": "13"},
                "output": {"hash": "14"},
            },
            "/pool/GlobalAveragePool": {
                "input": {"hash": "14"},
                "output": {"hash": "15"},
            },
            "/fc/Gemm": {
                "fc.weight": {"hash": "15"},
                "input": {"hash": "15"},
                "output": {"hash": "16"},
            },
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Two-stage run_pot_qat
# ---------------------------------------------------------------------------


def test_two_stage_pot_qat_recalibrates_and_freezes_stage2(tmp_path, monkeypatch):
    cfg = _res_dws_cfg()
    torch.manual_seed(0)
    fused, _ = fuse_model(build_model_from_cfg(cfg), verify=False)
    xtr, ytr, xva, yva = _synth(16)

    ep0_json = _write_full_mock_esp_json(tmp_path / "ep0.json", s_conv=0.015625, s_add_out=0.125, s_fc_out=0.0625)
    recalib_json = _write_full_mock_esp_json(tmp_path / "recalib.json", s_conv=0.015625, s_add_out=0.5, s_fc_out=0.25)

    recalib_calls: list[nn.Module] = []
    stage2_snapshots: list[list[tuple[str, torch.Tensor]]] = []

    def recalib_cb(unwrapped_s1: nn.Module) -> Path:
        # Must receive clean unwrapped PyTorch module
        for m in unwrapped_s1.modules():
            assert not isinstance(m, (PoTQuantAct, PoTQuantPool, PoTQuantResidualBlock, PoTQuantConv2d, PoTQuantLinear))
        recalib_calls.append(unwrapped_s1)
        return recalib_json

    real_stage_loop = quant_hardening._run_qat_stage_loop

    def spy_stage_loop(qat_model, *args, **kwargs):
        if kwargs.get("stage_label") == "stage1":
            for o in iter_pot_observers(qat_model):
                assert o.freeze_scales is False
        res = real_stage_loop(qat_model, *args, **kwargs)
        if kwargs.get("stage_label") == "stage2":
            stage2_snapshots.append([(n, m.act_max.detach().clone()) for n, m in qat_model.named_modules() if hasattr(m, "act_max")])
        return res

    # Capture Stage-2 entry observers via apply_esp_ppq_scales spy
    real_apply = quant_hardening.apply_esp_ppq_scales
    stage2_entry: list[tuple[str, torch.Tensor]] = []

    def spy_apply(qm, scales_map):
        matched = real_apply(qm, scales_map)
        if len(recalib_calls) == 1 and not stage2_entry:
            for n, m in qm.named_modules():
                if hasattr(m, "act_max"):
                    stage2_entry.append((n, m.act_max.detach().clone()))
        return matched

    monkeypatch.setattr(quant_hardening, "_run_qat_stage_loop", spy_stage_loop)
    monkeypatch.setattr(quant_hardening, "apply_esp_ppq_scales", spy_apply)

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
        calib_mode="esp_ppq",
        esp_ppq_json_path=ep0_json,
        self_kd_alpha=0.80,
        kure_lambda=0.0,
        stage1_unfrozen_epochs=2,
        stage1_lr=1e-4,
        recalibrate_callback=recalib_cb,
        log=lambda _m: None,
    )

    assert len(recalib_calls) == 1
    assert info["two_stage"] is True
    assert info["stage1_epochs"] == 2
    assert info["recalibrated_scales_matched"] == len(stage2_entry)
    assert info["recalibrated_scale_changes_count"] >= 2
    assert isinstance(info["unwrapped_pytorch_fp32_val"], float)
    assert info["best_fakeq_val"] == info["best_qat_val_acc"]

    # Check exact act_max = 127.0 * scale_esp_ppq applied after Stage 1 and frozen bit-for-bit in Stage 2
    entry_map = dict(stage2_entry)
    assert float(compute_pot_scale(entry_map["features.1.out_q"]).item()) == pytest.approx(0.5)
    assert float(compute_pot_scale(entry_map["fc.out_q"]).item()) == pytest.approx(0.25)
    assert len(stage2_snapshots) == 1
    for (n0, t0), (n1, t1) in zip(stage2_entry, stage2_snapshots[0]):
        assert n0 == n1
        assert torch.equal(t0, t1), f"Stage 2 mutated frozen act_max for {n0}"

    for m in unwrapped.modules():
        assert not isinstance(m, (PoTQuantAct, PoTQuantPool, PoTQuantResidualBlock, PoTQuantConv2d, PoTQuantLinear))
        assert len(m._forward_hooks) == 0


# ---------------------------------------------------------------------------
# 2. Fingerprinting & prefer_annealed_checkpoint default
# ---------------------------------------------------------------------------


def test_post_fingerprint_tracks_stage1_and_prefer_annealed_default(tmp_path):
    default_rc = colab_runner.RunConfig.for_spec("EXP-01-c3_96", run_name="x", run_dir=tmp_path)
    assert default_rc.prefer_annealed_checkpoint is False
    assert default_rc.qat_stage1_unfrozen_epochs == 0

    rc0 = colab_runner.RunConfig.for_spec(
        "custom",
        run_name="x",
        run_dir=tmp_path,
        custom_cfg=_res_dws_cfg(),
        qat_stage1_unfrozen_epochs=0,
    )
    rc8 = colab_runner.RunConfig.for_spec(
        "custom",
        run_name="x",
        run_dir=tmp_path,
        custom_cfg=_res_dws_cfg(),
        qat_stage1_unfrozen_epochs=8,
    )
    assert rc0.fp32_fingerprint() == rc8.fp32_fingerprint()
    assert rc0.post_fingerprint("deadbeef", git_sha="296a722") != rc8.post_fingerprint("deadbeef", git_sha="296a722")


# ---------------------------------------------------------------------------
# 3. Variant schema, cache reuse, QAT-D/E/F, and safe promotion
# ---------------------------------------------------------------------------


def test_ablation_schema_cache_reuse_and_safe_promotion(tmp_path, monkeypatch):
    cfg = _res_dws_cfg()
    torch.manual_seed(0)
    m = build_model_from_cfg(cfg)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state_dict": m.state_dict(), "best_epoch": 315}, run_dir / "best_fp32.pth")
    (run_dir / "run_x.onnx").write_bytes(b"old-onnx")
    (run_dir / "run_x_summary.json").write_text(
        json.dumps({"run_name": "run_x", "exp_spec": "custom", "winner": "qat", "val_int8": 0.6373, "score": 0.05346}),
        encoding="utf-8",
    )

    # Cached diag_transfer + cached QAT-A/B/C
    diag_dir = run_dir / "diag_transfer"
    cand_dir = diag_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.joinpath("diag_summary.json").write_text(
        json.dumps(
            {
                "recommended_fp32_source": "best_ema",
                "recommended_run_cle": True,
                "best_ptq0_candidate": "best_ema_cle0",
                "best_ptq0_int8_val": 0.60,
                "ptq0_matrix": [{"candidate": "best_ema_cle0", "score": 0.05346}],
            }
        ),
        encoding="utf-8",
    )
    for tag, cle_b in (("best_ema_cle0", False), ("best_ema_cle1", True)):
        _write_full_mock_esp_json(cand_dir / f"{tag}.json")
        cand_dir.joinpath(f"{tag}.eval.json").write_text(
            json.dumps({"acc_int8": 0.60, "acc_float": 0.65, "drop_fp32_int8_pp": 5.0, "score": 0.05346}),
            encoding="utf-8",
        )

    ab_dir = run_dir / "qat_ablation"
    ab_dir.mkdir(parents=True, exist_ok=True)
    for tag, acc in (("QAT-A", 0.6373), ("QAT-B", 0.6355), ("QAT-C", 0.6326)):
        (ab_dir / f"run_x_{tag}.onnx").write_bytes(f"onnx-{tag}".encode())
        (ab_dir / f"run_x_{tag}.espdl").write_bytes(f"espdl-{tag}".encode())
        _write_full_mock_esp_json(ab_dir / f"run_x_{tag}.json", s_conv=0.015625)
        (ab_dir / f"run_x_{tag}.eval.json").write_text(
            json.dumps(
                {
                    "acc_int8": acc,
                    "acc_float": 0.60,
                    "drop_fp32_int8_pp": -3.73,
                    "pesos_kib": 80.0,
                    "pico_activaciones_kib": 20.0,
                    "macs": 2840000,
                    "macs_m": 2.84,
                    "score": 0.05346,
                    "niveles": ["Bronce", "Plata"],
                    "compite": True,
                    "clears_bronce_buf": False,
                }
            ),
            encoding="utf-8",
        )

    xtr, ytr, xva, yva = _synth(16)
    monkeypatch.setattr(
        colab_runner,
        "load_gpu_splits",
        lambda dev=None: {"xtr": xtr, "ytr": ytr, "xcal": xva, "ycal": yva, "xva_eval": xva, "yva_eval": yva},
    )
    monkeypatch.setattr(
        colab_runner,
        "recalibrate_with_esp_ppq",
        lambda mod, xc, wd, tag="s1": _write_full_mock_esp_json(Path(wd) / f"{tag}.json", s_conv=0.015625, s_add_out=0.5),
    )

    qat_calls: list[dict] = []

    def fake_run_pot_qat(base_mod, *args, **kwargs):
        qat_calls.append(dict(kwargs))
        return base_mod, {
            "two_stage": int(kwargs.get("stage1_unfrozen_epochs", 0)) > 0,
            "stage1_epochs": int(kwargs.get("stage1_unfrozen_epochs", 0)),
            "recalibrated_scales_matched": 12 if kwargs.get("stage1_unfrozen_epochs", 0) > 0 else 0,
            "recalibrated_scale_changes_count": 2 if kwargs.get("stage1_unfrozen_epochs", 0) > 0 else 0,
            "best_qat_val_acc": 0.642,
            "best_fakeq_val": 0.642,
            "epoch0_val_acc": 0.60,
            "unwrapped_pytorch_fp32_val": 0.641,
            "best_epoch": 5,
            "best_branch": "ema",
            "calib_mode": kwargs.get("calib_mode", "esp_ppq"),
            "freeze_act_scales": kwargs.get("freeze_act_scales", True),
            "history": [],
        }

    monkeypatch.setattr(colab_runner, "run_pot_qat", fake_run_pot_qat)

    # First run: all D/E/F fail gate (val=0.645 with bad input_scale=0.03125 -> competition_gate_ok=False)
    def eval_bad_scale(onnx_path, json_out, *, espdl_path=None, device="cpu", n_val=None, **_kw):
        p = Path(espdl_path)
        p.write_bytes(b"espdl-new")
        _write_full_mock_esp_json(p.with_suffix(".json"), s_conv=0.03125)
        payload = {
            "acc_int8": 0.645,
            "acc_float": 0.65,
            "drop_fp32_int8_pp": 0.5,
            "pesos_kib": 80.0,
            "pico_activaciones_kib": 20.0,
            "macs": 2840000,
            "macs_m": 2.84,
            "score": 0.05346,
            "niveles": ["Bronce", "Plata"],
            "compite": True,
            "clears_bronce_buf": True,
        }
        Path(json_out).write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(colab_runner, "run_eval_val_subprocess", eval_bad_scale)
    rc = colab_runner.RunConfig.for_spec(
        "custom",
        run_name="run_x",
        run_dir=run_dir,
        custom_cfg=cfg,
        epochs=2,
        anneal_epochs=1,
        bs=8,
        qat_epochs=1,
        warmup_epochs=0,
        allow_short=True,
        device="cpu",
    )

    out_blocked = colab_runner.run_qat_ablation_suite(
        rc,
        variants=["QAT-D", "QAT-E", "QAT-F"],
        force_diag=False,
        force_variants=False,
        promote_if_gate_ok=True,
        log=lambda _m: None,
    )
    assert len(qat_calls) == 3
    assert qat_calls[0]["stage1_unfrozen_epochs"] == 0 and qat_calls[0]["kure_lambda"] == 0.0
    assert qat_calls[1]["stage1_unfrozen_epochs"] == 8 and qat_calls[1]["kure_lambda"] == 0.0
    assert qat_calls[2]["stage1_unfrozen_epochs"] == 8 and qat_calls[2]["kure_lambda"] == 0.0

    assert [r["variant"] for r in out_blocked["variants"]] == ["QAT-A", "QAT-B", "QAT-C", "QAT-D", "QAT-E", "QAT-F"]
    for r in out_blocked["variants"]:
        for key in ("input_scale", "niveles", "clears_bronce_buf", "competition_gate_ok"):
            assert key in r
    assert out_blocked["promoted"] is False
    assert (run_dir / "run_x.onnx").read_bytes() == b"old-onnx"

    # Second run with force_variants=False: zero new QAT calls!
    qat_calls.clear()
    out_cached = colab_runner.run_qat_ablation_suite(
        rc,
        variants=["QAT-D", "QAT-E", "QAT-F"],
        force_diag=False,
        force_variants=False,
        promote_if_gate_ok=False,
        log=lambda _m: None,
    )
    assert len(qat_calls) == 0
    assert all(r["cached"] is True for r in out_cached["variants"])

    # Third run with force_variants=True and passing gate on QAT-F (0.646, scale=0.015625) -> promotes QAT-F
    def eval_pass_gate(onnx_path, json_out, *, espdl_path=None, device="cpu", n_val=None, **_kw):
        p = Path(espdl_path)
        name_tag = Path(onnx_path).stem
        acc = 0.646 if "QAT-F" in name_tag else 0.641
        p.write_bytes(f"espdl-{name_tag}".encode())
        _write_full_mock_esp_json(p.with_suffix(".json"), s_conv=0.015625)
        payload = {
            "acc_int8": acc,
            "acc_float": 0.65,
            "drop_fp32_int8_pp": round(100.0 * (0.65 - acc), 3),
            "pesos_kib": 80.0,
            "pico_activaciones_kib": 20.0,
            "macs": 2840000,
            "macs_m": 2.84,
            "score": 0.05346,
            "niveles": ["Bronce", "Plata"],
            "compite": True,
            "clears_bronce_buf": True,
        }
        Path(json_out).write_text(json.dumps(payload), encoding="utf-8")
        return payload

    monkeypatch.setattr(colab_runner, "run_eval_val_subprocess", eval_pass_gate)
    out_prom = colab_runner.run_qat_ablation_suite(
        rc,
        variants=["QAT-D", "QAT-E", "QAT-F"],
        force_diag=False,
        force_variants=True,
        promote_if_gate_ok=True,
        log=lambda _m: None,
    )
    assert out_prom["promoted"] is True
    assert out_prom["promoted_variant"] == "QAT-F"
    promoted_summary = json.loads((run_dir / "run_x_summary.json").read_text(encoding="utf-8"))
    assert promoted_summary["winner"] == "ablation:QAT-F"
    assert promoted_summary["competition_gate_ok"] is True
    assert promoted_summary["input_scale"] == pytest.approx(0.015625)
    assert promoted_summary["test_split_used"] is False
    assert (run_dir / "run_x.espdl").read_bytes() == b"espdl-run_x_QAT-F"


# ---------------------------------------------------------------------------
# 4. Notebook checks for v3 updates
# ---------------------------------------------------------------------------


def test_phase4_notebook_two_stage_toggles_and_empty_outputs():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(str(NOTEBOOK), as_version=4)
    nbformat.validate(nb)

    emoji_re = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    by_id = {c.get("id"): c for c in nb.cells}
    for idx, c in enumerate(nb.cells):
        src = c.source
        assert not emoji_re.search(src), f"Emoji in cell {idx} {c.get('id')}"
        if c["cell_type"] == "code":
            ast.parse(src)
            assert c.get("outputs", []) == [], f"Cleared outputs expected in {c.get('id')}"
            assert c.get("execution_count") is None
            assert "phase2.colab_runner" not in src
            assert "phase3" not in src

    assert 'REPO_BRANCH = "aml-dev-phase4"' in by_id["sec-3-repo-code"]["source"]

    sec5 = by_id["sec-5-config-code"]["source"]
    assert "PREFER_ANNEALED_CHECKPOINT = False" in sec5
    assert "QAT_TWO_STAGE = False" in sec5
    assert "QAT_STAGE1_UNFROZEN_EPOCHS = 5 if QAT_TWO_STAGE else 0" in sec5

    sec11 = by_id["sec-11-diag-ablation-code"]["source"]
    for needle in (
        'ABLATION_VARIANTS = ["QAT-G", "QAT-H", "QAT-I"]',
        "FORCE_DIAG = False",
        "FORCE_VARIANTS = False",
        "PROMOTE_IF_GATE_OK = True",
        "qat_ablation_summary.json",
    ):
        assert needle in sec11
