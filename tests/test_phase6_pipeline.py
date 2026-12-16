"""Offline pytest checks for Phase 6 modules, Rule 1 HITL lock, and Colab notebook integrity."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import nbformat
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase6 import runner, test_phase6


def test_phase6_algebraic_fusion_and_dry_run():
    test_phase6.test_mobileone_algebraic_fusion()
    test_phase6.test_wrn_distill_anneal_and_sim_bn_qat_dry_run()


def test_phase6_preflight_all_candidates():
    test_phase6.test_preflight_all_candidates_and_espdl()


def test_phase6_rule1_and_hitl_lock(tmp_path):
    for mod in ("models.py", "teacher.py", "distill_trainer.py", "qat_v3.py", "test_phase6.py"):
        src = (REPO_ROOT / "phase6" / mod).read_text(encoding="utf-8")
        assert '["test"]' not in src and "['test']" not in src

    ox = tmp_path / "cand.onnx"
    ox.write_bytes(b"fake-onnx")
    with pytest.raises(PermissionError, match="HUMAN_APPROVED_FINAL_TEST"):
        runner.promote_bronce_official(ox, human_approved_final_test=False)

    # Gate checks refuse sub-threshold candidates even if approved
    bad_sum = tmp_path / "cand_summary.json"
    bad_sum.write_text(json.dumps({"val_int8": 0.635, "score": 0.045, "test_split_used": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="0.642"):
        runner.promote_bronce_official(ox, summary_path=bad_sum, human_approved_final_test=True, deliverables_dir=tmp_path)


def test_phase6_notebook_integrity_and_zero_emojis():
    nb_path = REPO_ROOT / "notebooks" / "phase6_final_push_colab.ipynb"
    nb = nbformat.read(str(nb_path), as_version=4)
    nbformat.validate(nb)

    full_src = []
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            assert not cell.outputs, f"Notebook code cell {idx} must have empty outputs"
            lines = [ln for ln in cell.source.splitlines() if not ln.lstrip().startswith(("!", "%"))]
            ast.parse("\n".join(lines), filename=f"phase6_nb_{idx}")
        full_src.append(cell.source)

    joined = "\n".join(full_src)
    assert 'REPO_BRANCH = "aml-dev-phase6"' in joined
    assert "HUMAN_APPROVED_FINAL_TEST = False" in joined
    assert "runtime.unassign()" in joined

    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    for p in list((REPO_ROOT / "phase6").glob("*.py")) + [nb_path]:
        assert not emoji_re.findall(p.read_text(encoding="utf-8")), f"Emoji found in {p}"
