"""Offline deterministic CPU unit tests for Phase 5 EXP-06b Oro preparation."""

from __future__ import annotations

import ast
import copy
import json
import os
import sys
from pathlib import Path

import onnx
import pytest
import torch

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("PYTHONUTF8", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for _p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import evaluar
from phase2.models import build_model_from_cfg, export_onnx_safe, fuse_model
from phase4 import colab_runner, diag_qat_transfer, quant_hardening


def _make_fake_esp_ppq_json(path: Path, scales: dict[str, tuple[str, float, int, str]]) -> Path:
    configs: dict[str, dict] = {}
    values: dict[str, dict] = {}
    for idx, (tname, (op_name, sc, bits, state)) in enumerate(scales.items(), start=1):
        h = 1000 + idx
        configs.setdefault(op_name, {})[tname] = {
            "bit_width": bits,
            "state": state,
            "hash": h,
            "dominator": h,
        }
        values[str(h)] = {"scale": sc}
    path.write_text(json.dumps({"configs": configs, "values": values}), encoding="utf-8")
    return path


def test_qadw_exp06b_fusion_cle_esp_match_and_epoch0_parity(tmp_path):
    rc = colab_runner.RunConfig.for_spec(
        "EXP-06b",
        run_name="exp06b_parity",
        run_dir=tmp_path,
    )
    cfg = colab_runner.resolve_cfg(rc)
    torch.manual_seed(42)
    model = build_model_from_cfg(cfg).eval()

    fused, fuse_diff = fuse_model(model, verify=True, tol=1e-4)
    assert fuse_diff < 1e-5
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in fused.modules())

    cle, cle_pairs, cle_diff = quant_hardening.apply_cle_auto(fused, tol=1e-4)
    assert cle_pairs == 9
    assert cle_diff < 1e-5

    onnx_p = tmp_path / "exp06b.onnx"
    espdl_p = tmp_path / "exp06b.espdl"
    export_onnx_safe(cle, onnx_p)
    onnx.save(evaluar.simplificar(onnx.load(str(onnx_p))), str(onnx_p))

    g_eval = torch.Generator().manual_seed(7)
    x_calib = torch.randn(32, 3, 32, 32, generator=g_eval)
    x_test = torch.randn(16, 3, 32, 32, generator=g_eval)
    calib_batches = [x_calib[i : i + 16] for i in range(0, len(x_calib), 16)]

    with quant_hardening.quiet_esp_ppq_io():
        graph = evaluar.cuantizar(onnx_p, espdl_p, calib_batches, "cpu")
    json_p = espdl_p.with_suffix(".json")
    assert json_p.is_file()

    qat = quant_hardening.wrap_pot_qat(cle, quantize_aux_ops=True)
    observers = quant_hardening.iter_pot_observers(qat)
    matched = quant_hardening.calibrate_pot_qat_esp_ppq(qat, x_calib, esp_ppq_json_path=json_p)
    assert len(observers) == 14
    assert matched == len(observers) == 14

    qat.eval()
    from esp_ppq.executor import TorchExecutor

    ex = TorchExecutor(graph=graph, device="cpu")
    with torch.no_grad():
        fq_out = qat(x_test)
        ppq_out = ex.forward(x_test)[0]
    max_logit_diff = float((fq_out - ppq_out).abs().max().item())
    assert max_logit_diff < 1e-5
    assert torch.equal(fq_out.argmax(dim=1), ppq_out.argmax(dim=1))


def test_ema_tie_breaking_intra_and_inter_epoch():
    raw_m = torch.nn.Linear(4, 4)
    ema_m = torch.nn.Linear(4, 4)

    # Exact tie and near-tie (<= 0.05 pp) inside _select_qat_candidate must pick EMA
    for acc_raw, acc_ema in ((0.63750, 0.63750), (0.63750, 0.63710)):
        acc, branch, src = quant_hardening._select_qat_candidate(
            raw_m, ema_m, acc_raw, acc_ema, "max_raw_ema"
        )
        assert branch == "ema"
        assert acc == pytest.approx(acc_ema)
        assert src is ema_m

    # Meaningful raw lead (> 0.05 pp) still selects raw
    acc, branch, src = quant_hardening._select_qat_candidate(
        raw_m, ema_m, 0.63820, 0.63750, "max_raw_ema"
    )
    assert branch == "raw"
    assert acc == pytest.approx(0.63820)
    assert src is raw_m

    # Inter-epoch: raw@ep16=0.6375 replaced by ema@ep21=0.6375 (and even 0.6371)
    assert quant_hardening._should_replace_best_qat(0.63750, "ema", 0.63750, "raw", "max_raw_ema") is True
    assert quant_hardening._should_replace_best_qat(0.63710, "ema", 0.63750, "raw", "max_raw_ema") is True
    # Inter-epoch: ema@ep16=0.6375 NOT replaced by raw=0.6378 (+0.03 pp <= 0.05 pp)
    assert quant_hardening._should_replace_best_qat(0.63780, "raw", 0.63750, "ema", "max_raw_ema") is False
    assert quant_hardening._should_replace_best_qat(0.63820, "raw", 0.63750, "ema", "max_raw_ema") is True


def test_diff_esp_ppq_scale_tables_synthetic_and_reglite(tmp_path):
    base_scales = {
        "features.6.dw.0.weight": ("/features/features.6/dw/dw.0/Conv", 0.0078125, 8, "ACTIVATED"),
        "features.6.dw.0.bias": ("/features/features.6/dw/dw.0/Conv", 0.0009765625, 20, "PASSIVE"),
        "/features/features.5/pw/pw.1/Relu_output_0": (
            "/features/features.5/pw/pw.0/Conv",
            0.125,
            8,
            "ACTIVATED",
        ),
    }
    p_a = _make_fake_esp_ppq_json(tmp_path / "a.json", base_scales)
    p_same = _make_fake_esp_ppq_json(tmp_path / "same.json", base_scales)
    same_diff = diag_qat_transfer.diff_esp_ppq_scale_tables(p_a, p_same)
    assert same_diff["total_shifts"] == 0

    shifted = copy.deepcopy(base_scales)
    shifted["features.6.dw.0.weight"] = ("/features/features.6/dw/dw.0/Conv", 0.015625, 8, "ACTIVATED")
    shifted["features.6.dw.0.bias"] = ("/features/features.6/dw/dw.0/Conv", 0.001953125, 20, "PASSIVE")
    shifted["/features/features.5/pw/pw.1/Relu_output_0"] = (
        "/features/features.5/pw/pw.0/Conv",
        0.25,
        8,
        "ACTIVATED",
    )
    p_b = _make_fake_esp_ppq_json(tmp_path / "b.json", shifted)
    sd = diag_qat_transfer.diff_esp_ppq_scale_tables(p_a, p_b)
    assert sd["total_shifts"] == 3
    assert sd["n_weight_shifts"] == 1
    assert sd["n_act_shifts"] == 1
    assert sd["n_bias_shifts"] == 1

    # Also cross-check against real reglite artifacts when available on disk
    reglite_dir = REPO_ROOT / "runs" / "runs" / "exp01_c2_76_c3_84_p4_long350_reglite"
    ptq_real = reglite_dir / "exp01_c2_76_c3_84_p4_long350_reglite_ptq0_main.json"
    qat_real = reglite_dir / "exp01_c2_76_c3_84_p4_long350_reglite_qat.json"
    if ptq_real.is_file() and qat_real.is_file():
        real_sd = diag_qat_transfer.diff_esp_ppq_scale_tables(ptq_real, qat_real)
        assert real_sd["n_weight_shifts"] == 0
        assert real_sd["n_act_shifts"] == 2
        assert real_sd["n_bias_shifts"] == 2
        assert real_sd["total_shifts"] == 4


def test_exp06b_preflight_pipeline_version_and_oro_gate(tmp_path):
    assert colab_runner.PIPELINE_VERSION == "phase5"

    rc = colab_runner.RunConfig.for_spec(
        "EXP-06b",
        run_name="exp06b_p5_long350",
        run_dir=tmp_path,
        epochs=350,
    )
    assert rc.cutmix_prob == 0.0
    assert rc.kd_mode == "logit_std"
    assert rc.alpha == pytest.approx(0.45)
    assert rc.T == pytest.approx(3.0)
    assert rc.wd == pytest.approx(2e-4)
    assert rc.wd_dw_mult == pytest.approx(0.20)

    rep = colab_runner.run_preflight(rc, work_dir=tmp_path)
    assert rep["n_clip"] == 0
    assert rep["n_bn"] == 0
    assert rep["rapido_returncode"] == 0
    assert "Oro" in rep["tiers_structural"]
    assert rep["pred_espdl_kib"] <= 61.5
    assert rep["peak_ram_kib"] <= 16.0
    assert rep["macs_m"] <= 2.00

    ev_pass = {
        "niveles": ["Oro"],
        "acc_int8": 0.605,
        "pesos_kib": 61.98,
        "pico_activaciones_kib": 15.0,
        "macs_m": 1.928,
    }
    assert colab_runner._compute_oro_upgrade_gate_ok(ev_pass, 0.015625) is True
    assert colab_runner._compute_oro_upgrade_gate_ok({**ev_pass, "acc_int8": 0.595}, 0.015625) is False
    assert colab_runner._compute_oro_upgrade_gate_ok({**ev_pass, "pesos_kib": 64.2}, 0.015625) is False


def test_phase5_colab_notebook_structure_and_defaults():
    nbformat = pytest.importorskip("nbformat")
    nb_path = REPO_ROOT / "notebooks" / "entrenamiento_phase5_colab.ipynb"
    assert nb_path.is_file()
    raw = nb_path.read_text(encoding="utf-8")
    assert not [ch for ch in raw if ord(ch) > 0x2600]

    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    sec3 = sec5 = sec11 = ""
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            assert not cell.outputs, f"Phase 5 template cell {idx} should have empty outputs"
            lines = [ln for ln in cell.source.splitlines() if not ln.lstrip().startswith(("!", "%"))]
            ast.parse("\n".join(lines), filename=f"phase5_nb_cell_{idx}")
        if cell.get("id") == "sec-3-repo-code":
            sec3 = cell.source
        elif cell.get("id") == "sec-5-config-code":
            sec5 = cell.source
        elif cell.get("id") == "sec-11-diag-ablation-code":
            sec11 = cell.source

    assert 'REPO_BRANCH = "aml-dev-phase5"' in sec3
    for expected in (
        'EXP_SPEC = "EXP-06b"',
        'RUN_NAME = "exp06b_p5_long350"',
        "EPOCAS = 350",
        "ANNEAL_EPOCHS = 10",
        "PREFER_ANNEALED_CHECKPOINT = False",
        "CUTMIX_PROB = 0.0",
        "TRIVIAL_AUG_PROB = 0.25",
        "CUTOUT_SIZE = 6",
        'KD_MODE = "logit_std"',
        "WD = 2.0e-4",
        "WD_FC_MULT = 2.0",
        "WD_DW_MULT = 0.20",
        "RUN_CLE = True",
        "RUN_POT_QAT = True",
        'QAT_CALIB_MODE = "esp_ppq"',
        "QAT_FREEZE_ACT_SCALES = True",
        "QAT_TWO_STAGE = False",
        "QAT_LR = 5e-5",
        "QAT_SELF_KD_ALPHA = 0.80",
        "KURE_LAMBDA = 0.0",
        "QAT_ACT_OVERFLOW_LAMBDA = 0.0",
    ):
        assert expected in sec5, f"Missing {expected!r} in Section 5"
    assert "RUN_QAT_ABLATIONS = False" in sec11
