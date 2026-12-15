"""Offline deterministic CPU unit tests for Phase 5 EXP-06b Oro preparation."""

from __future__ import annotations

import ast
import copy
import json
import os
import re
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
from phase5 import colab_runner, diag_qat_transfer, promote_oro, quant_hardening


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

    sec3 = sec5 = sec8b = sec11 = ""
    by_id: dict[str, str] = {}
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            assert not cell.outputs, f"Phase 5 template cell {idx} should have empty outputs"
            lines = [ln for ln in cell.source.splitlines() if not ln.lstrip().startswith(("!", "%"))]
            ast.parse("\n".join(lines), filename=f"phase5_nb_cell_{idx}")
        if cell.get("id"):
            by_id[cell["id"]] = cell.source
        if cell.get("id") == "sec-3-repo-code":
            sec3 = cell.source
        elif cell.get("id") == "sec-5-config-code":
            sec5 = cell.source
        elif cell.get("id") == "sec-8b-recovery-code":
            sec8b = cell.source
        elif cell.get("id") == "sec-11-diag-ablation-code":
            sec11 = cell.source

    assert 'REPO_BRANCH = "aml-dev-phase5"' in sec3
    for expected in (
        'EXP_SPEC = "EXP-06b"',
        'RUN_NAME = "exp06b_p5_long350"',
        "EPOCAS = 350",
        "ANNEAL_EPOCHS = 10",
        "PREFER_ANNEALED_CHECKPOINT = False",
        "FORCE_RETRAIN_FP32 = False",
        "FORCE_RERUN_POST = False",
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
    assert "from phase5 import colab_runner" in sec5
    assert "from phase5 import colab_runner" in sec8b
    assert "from phase5 import diag_qat_transfer" in sec11
    assert "from phase4 import colab_runner" not in nb_path.read_text(encoding="utf-8")
    assert "RUN_P5_QAT_RECOVERY = True" in sec8b
    assert "run_p5_qat_recovery(" in sec8b
    assert "RUN_QAT_ABLATIONS = False" in sec11
    assert "Fase 4" not in by_id.get("sec-7-static-header", "")
    assert "Phase 4" not in by_id.get("sec-8-train-code", "")
    for cid in ("sec-8-train-header", "sec-9-curves-header", "sec-9-curves-code"):
        txt = by_id.get(cid, "")
        assert "PoT-QAT v2" not in txt, f"Stale PoT-QAT v2 in {cid}"
        assert "QAT-v2" not in txt, f"Stale QAT-v2 in {cid}"

    sec14 = by_id.get("sec-13-summary", "")
    for expected in (
        "## 14. Run Summary & Next Steps",
        "### Q&A",
        "### Data Analysis Key Findings",
        "### Insights or Next Steps",
        "QAT-P5-REANCHOR",
        "61.85%",
    ):
        assert expected in sec14, f"Missing {expected!r} in sec-13-summary"

    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    for fpath in (
        REPO_ROOT / "phase5" / "promote_oro.py",
        REPO_ROOT / "phase5" / "colab_runner.py",
        nb_path,
    ):
        assert not emoji_re.findall(fpath.read_text(encoding="utf-8")), f"Emoji found in {fpath}"


def test_reanchor_dynamic_scale_attractor_exp06b(tmp_path):
    # Ensure zero hardcoded EXP-06b tensor names in production phase5 modules
    for mod_name in ("colab_runner.py", "quant_hardening.py"):
        src = (REPO_ROOT / "phase5" / mod_name).read_text(encoding="utf-8")
        assert "features.5/dw" not in src
        assert "GlobalAveragePool_output_0" not in src

    rc = colab_runner.RunConfig.for_spec(
        "EXP-06b",
        run_name="exp06b_reanchor",
        run_dir=tmp_path,
        epochs=2,
        anneal_epochs=1,
        bs=16,
        allow_short=True,
        device="cpu",
    )
    cfg = colab_runner.resolve_cfg(rc)
    torch.manual_seed(42)
    cle, _, _ = quant_hardening.apply_cle_auto(
        fuse_model(build_model_from_cfg(cfg).eval(), verify=False)[0], tol=1e-4
    )

    g = torch.Generator().manual_seed(11)
    xtr = torch.randn(32, 3, 32, 32, generator=g)
    ytr = torch.randint(0, 100, (32,), generator=g)
    xcal = torch.randn(32, 3, 32, 32, generator=g)
    xva = torch.randn(16, 3, 32, 32, generator=g)
    yva = torch.randint(0, 100, (16,), generator=g)

    # 1) Existing valid qat.json path is reused directly
    ptq_onnx = tmp_path / "ptq.onnx"
    export_onnx_safe(cle, ptq_onnx)
    onnx.save(evaluar.simplificar(onnx.load(str(ptq_onnx))), str(ptq_onnx))
    ptq_espdl = tmp_path / "ptq.espdl"
    with quant_hardening.quiet_esp_ppq_io():
        evaluar.cuantizar(ptq_onnx, ptq_espdl, [xcal[:16], xcal[16:]], "cpu")
    ptq_json = ptq_espdl.with_suffix(".json")

    existing_qat_json = tmp_path / "existing_qat.json"
    existing_qat_json.write_text(ptq_json.read_text(encoding="utf-8"), encoding="utf-8")
    p_reused, src_reused = colab_runner._resolve_reanchor_scale_json(
        cle, rc, xtr, ytr, xva, yva, xcal,
        ptq0_json=ptq_json, existing_qat_json=existing_qat_json, probe_dir=tmp_path / "probe1",
    )
    assert src_reused == "existing_qat_json"
    assert p_reused == existing_qat_json

    # 2) Missing existing qat.json triggers 3-epoch probe export on val[:512] and matches 14/14 ops
    p_probe, src_probe = colab_runner._resolve_reanchor_scale_json(
        cle, rc, xtr, ytr, xva, yva, xcal,
        ptq0_json=ptq_json, existing_qat_json=tmp_path / "absent.json", probe_dir=tmp_path / "probe2",
    )
    assert src_probe == "probe_3ep"
    assert p_probe.is_file()

    qat = quant_hardening.wrap_pot_qat(cle, quantize_aux_ops=True)
    matched = quant_hardening.calibrate_pot_qat_esp_ppq(qat, xcal, esp_ppq_json_path=p_probe)
    assert matched == len(quant_hardening.iter_pot_observers(qat)) == 14


def test_top_k_candidate_tracking_includes_early_and_best():
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(8, 10),
    ).eval()
    g = torch.Generator().manual_seed(3)
    xtr = torch.randn(16, 3, 8, 8, generator=g)
    ytr = torch.randint(0, 10, (16,), generator=g)
    xva = torch.randn(16, 3, 8, 8, generator=g)
    yva = torch.randint(0, 10, (16,), generator=g)

    cands: list[dict] = []
    unwrapped, info = quant_hardening.run_pot_qat(
        model,
        xtr,
        ytr,
        xva,
        yva,
        x_calib=xtr,
        epochs=4,
        bs=8,
        lr=1e-4,
        warmup_epochs=1,
        seed=42,
        device="cpu",
        quantize_aux_ops=True,
        freeze_act_scales=True,
        calib_mode="kl",
        top_k_candidates=3,
        candidate_models_out=cands,
    )
    assert isinstance(unwrapped, torch.nn.Module)
    assert 1 <= len(cands) <= 3
    assert len(info["top_k_summary"]) == len(cands)
    json.dumps(info)
    epochs_captured = [c["epoch"] for c in cands]
    assert info["best_epoch"] in epochs_captured
    assert any(ep in (1, 2) for ep in epochs_captured)
    for c in cands:
        assert not any(
            isinstance(m, (quant_hardening.PoTQuantConv2d, quant_hardening.PoTQuantLinear, quant_hardening.PoTQuantPool))
            for m in c["model"].modules()
        )


def test_oro_recovery_promotion_guard(tmp_path):
    rc = colab_runner.RunConfig.for_spec(
        "EXP-06b", run_name="exp06b_p5_long350", run_dir=tmp_path, epochs=350
    )
    summary_p = tmp_path / "exp06b_p5_long350_summary.json"
    summary_p.write_text(
        json.dumps(
            {
                "run_name": rc.run_name,
                "exp_spec": "EXP-06b",
                "winner": "ptq0",
                "fp32_best_ema_val": 0.6277,
                "fp32_fingerprint": "fp32abc",
                "source_fp32_sha256": "srcabc",
                "ptq0_val_int8": 0.6043,
                "val_int8": 0.6043,
            }
        ),
        encoding="utf-8",
    )

    v_onnx = tmp_path / "cand.onnx"
    v_espdl = tmp_path / "cand.espdl"
    v_json = tmp_path / "cand.json"
    v_info = tmp_path / "cand.info"
    v_eval = tmp_path / "cand.eval.json"
    v_onnx.write_bytes(b"onnx-data")
    v_espdl.write_bytes(b"espdl-data")
    v_json.write_text("{}", encoding="utf-8")
    v_info.write_text("info", encoding="utf-8")

    def _row(**ov):
        base = {
            "variant": "QAT-P5-LR15",
            "candidate_tag": "QAT-P5-LR15_ep5_ema",
            "best_epoch": 5,
            "best_branch": "ema",
            "epoch0_fakeq_val": 0.6045,
            "ep0_parity_delta_pp": 0.045,
            "qat_lr": 1.5e-5,
            "self_kd_alpha": 0.85,
            "unwrapped_fp32_val": 0.618,
            "cpu_int8_val": 0.6120,
            "end_to_end_quant_drop_pp": 1.57,
            "qat_scale_shifts_count": 0,
            "qat_act_scale_shifts": [],
            "qat_weight_scale_shifts": [],
            "qat_bias_scale_shifts": [],
            "espdl_kib": 62.06,
            "peak_sram_kib": 15.0,
            "macs_m": 1.928,
            "input_scale": 0.015625,
            "oro_hardware_ok": True,
            "oro_upgrade_gate_ok": True,
            "onnx_path": str(v_onnx),
            "espdl_path": str(v_espdl),
            "eval_json_path": str(v_eval),
        }
        base.update(ov)
        return base

    def _write_ev(acc=0.6120, kib=62.06, ram=15.0, macs=1.928, nivs=None):
        ev = {
            "modelo": "cand.onnx",
            "acc_int8": acc,
            "acc_float": 0.618,
            "drop_fp32_int8_pp": 0.6,
            "pesos_kib": kib,
            "pico_activaciones_kib": ram,
            "macs": int(macs * 1e6),
            "macs_m": macs,
            "score": 0.0402,
            "niveles": ["Oro"] if nivs is None else nivs,
            "compite": False,
        }
        v_eval.write_text(json.dumps(ev), encoding="utf-8")
        return ev

    # 1) Reject when <= ptq0 floor (60.43%)
    _write_ev(acc=0.6043)
    ok_tie, _ = colab_runner._promote_oro_recovery_winner(rc, tmp_path, _row(cpu_int8_val=0.6043))
    assert ok_tie is False

    # 2) Reject when Oro hardware caps violated (.espdl > 64.0 or oro_hardware_ok=False)
    ev_big = _write_ev(acc=0.6200, kib=64.5)
    hw_ok = colab_runner._check_oro_hardware_ok(ev_big, 0.015625)
    assert hw_ok is False
    ok_hw, _ = colab_runner._promote_oro_recovery_winner(
        rc, tmp_path, _row(cpu_int8_val=0.6200, espdl_kib=64.5, oro_hardware_ok=hw_ok)
    )
    assert ok_hw is False

    # 3) Promote when strictly > ptq0 floor and Oro hardware compliant
    _write_ev(acc=0.6150, kib=62.06, ram=15.0, macs=1.928, nivs=["Bronce", "Plata", "Oro"])
    ok_win, reason = colab_runner._promote_oro_recovery_winner(rc, tmp_path, _row(cpu_int8_val=0.6150))
    assert ok_win is True
    assert "promoted recovery:QAT-P5-LR15" in reason
    promoted_summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert promoted_summary["winner"] == "recovery:QAT-P5-LR15"
    assert promoted_summary["val_int8"] == pytest.approx(0.6150)
    assert promoted_summary["fp32_fingerprint"] == "fp32abc"
    assert promoted_summary["source_fp32_sha256"] == "srcabc"
    promoted_eval = json.loads((tmp_path / "exp06b_p5_long350.eval.json").read_text(encoding="utf-8"))
    assert promoted_eval["modelo"] == "exp06b_p5_long350.onnx"
    assert promoted_eval["acc_int8"] == pytest.approx(0.6150)


def test_oro_recovery_cached_rerun_idempotent_message(tmp_path):
    rc = colab_runner.RunConfig.for_spec(
        "EXP-06b", run_name="exp06b_p5_long350", run_dir=tmp_path, epochs=350
    )
    exact_acc = 2776 / 4488  # 0.6185383244... -> rounds to 0.61854 in candidate row
    summary_p = tmp_path / "exp06b_p5_long350_summary.json"
    final_onnx = tmp_path / "exp06b_p5_long350.onnx"
    final_espdl = tmp_path / "exp06b_p5_long350.espdl"
    v_onnx = tmp_path / "reanchor.onnx"
    v_espdl = tmp_path / "reanchor.espdl"
    v_eval = tmp_path / "reanchor.eval.json"

    final_onnx.write_bytes(b"promoted-onnx-bytes")
    v_onnx.write_bytes(b"promoted-onnx-bytes")
    final_espdl.write_bytes(b"espdl-bytes")
    v_espdl.write_bytes(b"espdl-bytes")
    v_eval.write_text(
        json.dumps(
            {
                "modelo": "reanchor.onnx",
                "acc_int8": exact_acc,
                "acc_float": 0.5856,
                "drop_fp32_int8_pp": -3.29,
                "pesos_kib": 62.06,
                "pico_activaciones_kib": 15.0,
                "macs": 1928000,
                "macs_m": 1.928,
                "score": 0.04036,
                "niveles": ["Oro"],
                "compite": False,
            }
        ),
        encoding="utf-8",
    )
    summary_p.write_text(
        json.dumps(
            {
                "run_name": rc.run_name,
                "exp_spec": "EXP-06b",
                "winner": "recovery:QAT-P5-REANCHOR",
                "fp32_best_ema_val": 0.6277,
                "ptq0_val_int8": 0.6043,
                "val_int8": exact_acc,
                "qat_best_epoch": 19,
                "qat_best_branch": "ema",
            }
        ),
        encoding="utf-8",
    )

    row = {
        "variant": "QAT-P5-REANCHOR",
        "candidate_tag": "QAT-P5-REANCHOR_ep19_ema",
        "best_epoch": 19,
        "best_branch": "ema",
        "cpu_int8_val": round(exact_acc, 5),
        "oro_hardware_ok": True,
        "oro_upgrade_gate_ok": True,
        "espdl_kib": 62.06,
        "peak_sram_kib": 15.0,
        "macs_m": 1.928,
        "input_scale": 0.015625,
        "onnx_path": str(v_onnx),
        "espdl_path": str(v_espdl),
        "eval_json_path": str(v_eval),
    }

    ok_cached, reason_cached = colab_runner._promote_oro_recovery_winner(
        rc, tmp_path, row, ptq0_floor=0.6043
    )
    assert ok_cached is True
    assert "already promoted recovery:QAT-P5-REANCHOR" in reason_cached
    assert "floor=60.43%" in reason_cached
    assert "floor=61.85%" not in reason_cached

    # Verify fresh promotion followed by immediate cached rerun preserves pre-recovery floor
    d2 = tmp_path / "fresh_cycle"
    d2.mkdir()
    (d2 / "exp06b_p5_long350_summary.json").write_text(
        json.dumps(
            {
                "run_name": rc.run_name,
                "exp_spec": "EXP-06b",
                "winner": "ptq0",
                "ptq0_val_int8": 0.6043,
                "val_int8": 0.6043,
            }
        ),
        encoding="utf-8",
    )
    rc2 = colab_runner.RunConfig.for_spec(
        "EXP-06b", run_name="exp06b_p5_long350", run_dir=d2, epochs=350
    )
    ok_first, reason_first = colab_runner._promote_oro_recovery_winner(
        rc2, d2, row, ptq0_floor=0.6043
    )
    assert ok_first is True
    assert reason_first.startswith("promoted recovery:QAT-P5-REANCHOR")
    assert "floor=60.43%" in reason_first

    ok_second, reason_second = colab_runner._promote_oro_recovery_winner(
        rc2, d2, row, ptq0_floor=0.6043
    )
    assert ok_second is True
    assert reason_second.startswith("already promoted recovery:QAT-P5-REANCHOR")
    assert "floor=60.43%" in reason_second


def test_promote_oro_gates_dry_run_and_apply(tmp_path):
    deliv = tmp_path / "entregables_finales"
    deliv.mkdir()
    bronce_onnx = deliv / "bronce.onnx"
    plata_onnx = deliv / "plata.onnx"
    oro_onnx = deliv / "oro.onnx"
    bronce_onnx.write_bytes(b"bronce-onnx")
    plata_onnx.write_bytes(b"plata-onnx")
    oro_onnx.write_bytes(b"old-oro-onnx")
    (deliv / "bronce.espdl").write_bytes(b"bronce-espdl")
    (deliv / "plata.espdl").write_bytes(b"plata-espdl")
    (deliv / "oro.espdl").write_bytes(b"old-oro-espdl")
    (deliv / "bronce_official.json").write_text(
        json.dumps({"modelo": "bronce.onnx", "acc_int8": 0.6357, "niveles": ["Bronce", "Plata"], "compite": True, "score": 0.06402}),
        encoding="utf-8",
    )
    (deliv / "plata_official.json").write_text(
        json.dumps({"modelo": "plata.onnx", "acc_int8": 0.6385, "niveles": ["Bronce", "Plata"], "compite": True, "score": 0.05346}),
        encoding="utf-8",
    )
    (deliv / "oro_official.json").write_text(
        json.dumps({"modelo": "oro.onnx", "acc_int8": 0.5880, "niveles": ["Oro"], "compite": False, "score": 0.03346}),
        encoding="utf-8",
    )

    cand_onnx = tmp_path / "exp06b_p5_long350.onnx"
    cand_onnx.write_bytes(b"new-oro-onnx-candidate")
    cand_sha = colab_runner.file_sha256(cand_onnx)
    cand_summary = tmp_path / "exp06b_p5_long350_summary.json"
    cand_summary.write_text(
        json.dumps(
            {
                "run_name": "exp06b_p5_long350",
                "promoted_onnx_sha256": cand_sha,
                "oro_upgrade_gate_ok": True,
                "test_split_used": False,
            }
        ),
        encoding="utf-8",
    )

    def _make_runner(metrics_override: dict | None = None, espdl_bytes: bytes = b"new-oro-espdl"):
        def _runner(onnx_p: Path, tmp_dir: Path):
            tmp_dir.mkdir(parents=True, exist_ok=True)
            esp = tmp_dir / "candidate.espdl"
            esp.write_bytes(espdl_bytes)
            esp.with_suffix(".info").write_text("layer info", encoding="utf-8")
            _make_fake_esp_ppq_json(
                esp.with_suffix(".json"),
                {"Conv_0": ("Conv_0", 0.015625, 8, "ACTIVE")},
            )
            # Ensure input_scale helper detects input tensor entry
            jdata = json.loads(esp.with_suffix(".json").read_text(encoding="utf-8"))
            jdata["configs"]["Conv_0"]["input"] = {"bit_width": 8, "state": "ACTIVE", "hash": 9999}
            jdata["values"]["9999"] = {"scale": 0.015625}
            esp.with_suffix(".json").write_text(json.dumps(jdata), encoding="utf-8")

            metrics = {
                "modelo": onnx_p.name,
                "parametros": 46584,
                "macs": 1928000,
                "pico_activaciones_bytes": 15360,
                "pico_en": "Conv_0",
                "pesos_bytes": 63552,
                "acc_int8": 0.6140,
                "acc_float": 0.5850,
                "niveles": ["Oro"],
                "nivel": "Oro",
                "compite": False,
                "score": 0.04036,
            }
            if metrics_override:
                metrics.update(metrics_override)
            return metrics, "mocked evaluar stdout", esp

        return _runner

    # Gate failure cases never overwrite oro.onnx even with apply=True
    for idx, bad_metrics in enumerate(
        [
            {"acc_int8": 0.5880},
            {"pesos_bytes": 65537},
            {"pico_activaciones_bytes": 16385},
            {"macs": 2_000_001},
            {"niveles": []},
        ]
    ):
        out_fail = tmp_path / f"fail_{idx}" / "oro_test_eval.json"
        res_fail = promote_oro.audit_and_promote_oro(
            cand_onnx,
            summary_path=cand_summary,
            output_json=out_fail,
            deliverables_dir=deliv,
            apply=True,
            eval_runner=_make_runner(bad_metrics),
        )
        assert res_fail["gates_passed"] is False
        assert res_fail["applied"] is False
        assert oro_onnx.read_bytes() == b"old-oro-onnx"

    # Dry-run writes audit JSON without modifying deliverables
    out_dry = tmp_path / "dry" / "oro_test_eval.json"
    res_dry = promote_oro.audit_and_promote_oro(
        cand_onnx,
        summary_path=cand_summary,
        output_json=out_dry,
        deliverables_dir=deliv,
        apply=False,
        eval_runner=_make_runner(),
    )
    assert res_dry["gates_passed"] is True
    assert res_dry["applied"] is False
    assert out_dry.is_file()
    assert oro_onnx.read_bytes() == b"old-oro-onnx"

    # Collision with plata.onnx refuses --apply
    coll_onnx = tmp_path / "coll.onnx"
    coll_onnx.write_bytes(b"plata-onnx")
    res_coll = promote_oro.audit_and_promote_oro(
        coll_onnx,
        output_json=tmp_path / "coll" / "oro_test_eval.json",
        deliverables_dir=deliv,
        apply=True,
        eval_runner=_make_runner(),
    )
    assert res_coll["distinct_ok"] is False
    assert res_coll["applied"] is False
    assert oro_onnx.read_bytes() == b"old-oro-onnx"

    # Passing --apply copies oro.*, updates oro_official.json, and writes summary tables
    out_apply = tmp_path / "apply" / "oro_test_eval.json"
    res_ok = promote_oro.audit_and_promote_oro(
        cand_onnx,
        summary_path=cand_summary,
        output_json=out_apply,
        deliverables_dir=deliv,
        apply=True,
        eval_runner=_make_runner(),
    )
    assert res_ok["gates_passed"] is True
    assert res_ok["distinct_ok"] is True
    assert res_ok["applied"] is True
    assert oro_onnx.read_bytes() == b"new-oro-onnx-candidate"
    assert (deliv / "oro.espdl").read_bytes() == b"new-oro-espdl"
    assert (deliv / "oro.info").read_text(encoding="utf-8") == "layer info"
    assert (deliv / "oro.json").is_file()
    oro_off = json.loads((deliv / "oro_official.json").read_text(encoding="utf-8"))
    assert oro_off["modelo"] == "oro.onnx"
    assert oro_off["acc_int8"] == pytest.approx(0.6140)
    assert bronce_onnx.read_bytes() == b"bronce-onnx"
    assert plata_onnx.read_bytes() == b"plata-onnx"
    assert (out_apply.parent / "deliverables_summary.json").is_file()
    assert (out_apply.parent / "deliverables_summary.md").is_file()
