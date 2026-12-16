"""Offline deterministic unit tests for phase4.plot_deliverables."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from phase4 import plot_deliverables

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cifar100_metadata_is_exact_100_to_20_mapping():
    meta = plot_deliverables.load_cifar100_label_metadata()
    assert len(meta["fine_names"]) == 100
    assert len(meta["coarse_names"]) == 20
    assert len(meta["fine_to_coarse"]) == 100
    assert len(meta["fine_order"]) == 100
    assert set(meta["fine_order"]) == set(range(100))
    for c_id, members in meta["coarse_to_fines"].items():
        assert len(members) == 5
        assert all(meta["fine_to_coarse"][f] == c_id for f in members)


def test_compute_confusion_artifacts_counts_and_top_pairs():
    meta = plot_deliverables.load_cifar100_label_metadata()
    c0_fines = meta["coarse_to_fines"][0]
    c1_fines = meta["coarse_to_fines"][1]
    # 4 correct, 2 intra-superclass errors (c0_fines[0] -> c0_fines[1]), 1 inter-superclass error
    y_true = np.array([c0_fines[0], c0_fines[0], c0_fines[0], c0_fines[1], c1_fines[0], c1_fines[1], c1_fines[2]])
    y_pred = np.array([c0_fines[0], c0_fines[1], c0_fines[1], c0_fines[1], c0_fines[2], c1_fines[1], c1_fines[2]])

    m = plot_deliverables.compute_confusion_artifacts(y_true, y_pred, meta, top_k=5)
    assert m["n_samples"] == 7
    assert m["correct_count"] == 4
    assert m["intra_superclass_errors"] == 2
    assert m["inter_superclass_errors"] == 1
    assert m["correct_count"] + m["intra_superclass_errors"] + m["inter_superclass_errors"] == 7
    assert int(m["cm_fine"].sum()) == 7
    assert int(m["cm_coarse"].sum()) == 7
    assert int(np.trace(m["cm_fine"])) == 4

    top0 = m["top_confused_pairs"][0]
    assert top0["true_id"] == c0_fines[0]
    assert top0["pred_id"] == c0_fines[1]
    assert top0["count"] == 2
    assert top0["same_superclass"] is True


def test_plot_functions_render_valid_pngs_and_have_no_emojis(tmp_path):
    meta = plot_deliverables.load_cifar100_label_metadata()
    rng = np.random.default_rng(42)
    all_metrics = {}
    for key, label in plot_deliverables.DELIVERABLE_SPECS:
        y_true = np.repeat(np.arange(100), 5)
        y_pred = y_true.copy()
        flip_idx = rng.choice(len(y_true), size=150, replace=False)
        y_pred[flip_idx] = rng.integers(0, 100, size=150)
        m = plot_deliverables.compute_confusion_artifacts(y_true, y_pred, meta)
        all_metrics[key] = m
        out_png = plot_deliverables.plot_model_confusion_panel(
            key, label, m, meta, tmp_path / f"confusion_{key}.png", split="test"
        )
        assert out_png.is_file() and out_png.stat().st_size > 10_000
        assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    cmp_png = plot_deliverables.plot_winners_confusion_comparison(
        all_metrics, meta, tmp_path / "confusion_comparativa.png", split="test"
    )
    assert cmp_png.is_file() and cmp_png.stat().st_size > 10_000
    assert cmp_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    par_png = plot_deliverables.plot_incremental_pareto(tmp_path / "pareto_inc.png")
    assert par_png.is_file() and par_png.stat().st_size > 10_000
    assert par_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    emoji_re = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    for rel in ("phase4/plot_deliverables.py", "tests/test_plot_deliverables.py"):
        assert not emoji_re.search((REPO_ROOT / rel).read_text(encoding="utf-8"))
