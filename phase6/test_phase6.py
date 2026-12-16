"""Fast offline CPU verification suite for Phase 6 (`PYTHONHASHSEED=0 python -m phase6.test_phase6`)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("PYTHONUTF8", "1")

import onnx
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCIAS_DIR = REPO_ROOT / "referencias"
for _p in (str(REFERENCIAS_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase2.models import export_onnx_safe
from phase6.distill_trainer import (
    cosine_feature_kd_loss,
    kure_weight_range_loss,
    logit_std_dkd_loss,
    train_student_distill,
)
from phase6.models import (
    PHASE6_CANDIDATES,
    MobileOneQARep3x3,
    MobileOneRepDWS,
    Phase6StudentNet,
    preflight_all_candidates,
)
from phase6.qat_v3 import (
    extract_train_kl4096_scales,
    run_sim_bn_fold_qat,
)
from phase6.teacher import WideResNet


def test_mobileone_algebraic_fusion() -> None:
    torch.manual_seed(42)
    x = torch.randn(4, 24, 16, 16)
    blocks = [
        ("MobileOneQARep3x3(s=1)", MobileOneQARep3x3(24, 24, stride=1, k_branches=4)),
        ("MobileOneQARep3x3(s=2)", MobileOneQARep3x3(24, 32, stride=2, k_branches=4)),
        ("MobileOneRepDWS(k=5,s=1)", MobileOneRepDWS(24, 24, stride=1, kernel_size=5, k_dw=4, k_pw=4)),
        ("MobileOneRepDWS(k=5,s=2)", MobileOneRepDWS(24, 32, stride=2, kernel_size=5, k_dw=4, k_pw=4)),
        ("MobileOneRepDWS(k=3,s=1)", MobileOneRepDWS(24, 24, stride=1, kernel_size=3, k_dw=4, k_pw=4)),
    ]
    for label, blk in blocks:
        blk.train()
        with torch.no_grad():
            _ = blk(torch.randn(8, 24, 16, 16))
        blk.eval()
        with torch.no_grad():
            y_raw = blk(x)
            fused_q = blk.fuse_for_qat()
            if isinstance(fused_q, tuple):
                dw_q, pw_q = fused_q
                y_qat = pw_q(dw_q(x))
                dw_e, pw_e = blk.fuse_for_export()
                y_exp = pw_e(dw_e(x))
            else:
                y_qat = fused_q(x)
                y_exp = blk.fuse_for_export()(x)
        d1 = float((y_raw - y_qat).abs().max().item())
        d2 = float((y_raw - y_exp).abs().max().item())
        assert d1 < 1e-5, f"{label} raw vs qat diff {d1:.3e} >= 1e-5"
        assert d2 < 1e-5, f"{label} raw vs export diff {d2:.3e} >= 1e-5"
    print("[PASS] test_mobileone_algebraic_fusion")


def test_preflight_all_candidates_and_espdl() -> list[dict]:
    rows = preflight_all_candidates(measure_espdl=True)
    assert len(rows) == 6
    for r in rows:
        assert r["valid"] is True, f"{r['candidate']} failed static screen: {r['errores']}"
        assert r["n_clip"] == 0, f"{r['candidate']} has Clip ops"
        assert r["n_bn_unfolded"] == 0, f"{r['candidate']} has unfolded BN"
        assert r["pico_activaciones_kib"] <= 32.0, f"{r['candidate']} RAM > 32 KiB"
        assert r["est_score"] <= 0.0475, f"{r['candidate']} est_score={r['est_score']} > 0.0475"
        assert r["espdl_ok"] is True, f"{r['candidate']} espdl failed: {r['espdl_error']}"
    print("[PASS] test_preflight_all_candidates_and_espdl (all 6 valid & < 0.0475)")
    return rows


def test_wrn_distill_anneal_and_sim_bn_qat_dry_run() -> None:
    torch.manual_seed(0)
    teacher = WideResNet(depth=28, widen_factor=6, num_classes=100, dropout=0.0).eval()
    student = Phase6StudentNet(PHASE6_CANDIDATES["P6-B2"])
    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 100, (4,))

    with torch.no_grad():
        t_logits, t_feat = teacher.forward_with_features(x)
    assert tuple(t_feat.shape) == (4, 384)

    projector = torch.nn.Linear(student.out_channels, teacher.feature_dim, bias=False)
    s_logits, s_feat = student.forward_with_features(x)
    loss = (
        logit_std_dkd_loss(s_logits, t_logits, y, alpha_tckd=1.0, beta_nckd=4.0, T=2.0)
        + cosine_feature_kd_loss(s_feat, t_feat, projector, lambda_feat=1.0)
        + kure_weight_range_loss(student, lambda_w=2e-4)
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in student.parameters())
    assert projector.weight.grad is not None and torch.isfinite(projector.weight.grad).all()

    # Dry-run 2-phase schedule + Simulated BN-Folding QAT v3 (train[:512] anchor)
    g = torch.Generator().manual_seed(7)
    x_tr_u8 = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8, generator=g)
    y_tr = torch.randint(0, 100, (16,), generator=g)
    x_va_u8 = torch.randint(0, 256, (520, 3, 32, 32), dtype=torch.uint8, generator=g)
    y_va = torch.randint(0, 100, (520,), generator=g)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        s_trained, tr_info = train_student_distill(
            Phase6StudentNet(PHASE6_CANDIDATES["P6-A1"]),
            teacher,
            tmp_dir,
            "dry_p6",
            x_tr_u8,
            y_tr,
            x_va_u8,
            y_va,
            main_epochs=2,
            anneal_epochs=1,
            bs=8,
            use_sam_anneal=True,
            seed=42,
            checkpoint_every=1,
            eval_every=1,
            device="cpu",
            log=lambda _m: None,
        )
        assert tr_info["promoted_stage"] == "anneal"

        exp_no_cle = s_trained.fuse_for_export(verify=True, tol=1e-5)
        scale_json = extract_train_kl4096_scales(
            exp_no_cle,
            torch.randn(32, 3, 32, 32, generator=g),
            tmp_dir / "kl",
            tag="dry_train512",
        )
        qat_ready = s_trained.fuse_for_qat(verify=True, tol=1e-5)
        raw_exp, ema_exp, qat_info = run_sim_bn_fold_qat(
            qat_ready,
            teacher,
            exp_no_cle,
            torch.randn(16, 3, 32, 32, generator=g),
            y_tr,
            torch.randn(8, 3, 32, 32, generator=g),
            y_va[512:],
            train_scale_json=scale_json,
            epochs=2,
            bn_freeze_epoch=2,
            bs=8,
            lr=1e-4,
            warmup_epochs=1,
            kure_lambda=2e-4,
            seed=42,
            device="cpu",
            log=lambda _m: None,
        )
        n_convs = len([m for m in qat_ready.features if hasattr(m, "conv")])
        assert qat_info["matched_ops"] == n_convs + 3  # convs + pool.in_q + pool.out_q + fc
        assert qat_info["history"][1]["bn_frozen"] is False
        assert qat_info["history"][2]["bn_frozen"] is True

        ox_path = tmp_dir / "exported_dry.onnx"
        export_onnx_safe(ema_exp, ox_path)
        ox_m = onnx.load(str(ox_path))
        ops = {n.op_type for n in ox_m.graph.node}
        assert "BatchNormalization" not in ops
        assert "Clip" not in ops
        inits = {i.name: tuple(i.dims) for i in ox_m.graph.initializer}
        assert all(384 not in dims for dims in inits.values()), "Projector leaked into exported ONNX!"
    print("[PASS] test_wrn_distill_anneal_and_sim_bn_qat_dry_run")


def main() -> int:
    test_mobileone_algebraic_fusion()
    rows = test_preflight_all_candidates_and_espdl()
    test_wrn_distill_anneal_and_sim_bn_qat_dry_run()
    print("\n--- Phase 6 Preflight Summary ---")
    for r in rows:
        print(
            f"  {r['candidate']}: fused={r['parametros']} real_espdl={r['real_espdl_kib']:.2f} KiB "
            f"RAM={r['pico_activaciones_kib']:.1f} KiB MACs={r['macs_m']:.3f}M score={r['real_score']:.5f} dw5={r['dw5x5']}"
        )
    print("\nAll 3/3 phase6 test suites PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
