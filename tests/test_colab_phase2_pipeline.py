"""Tests for the Phase 2 long-schedule training and PoT-QAT v2 upgrades."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import datos
from phase2 import colab_runner, trainer
from phase2.models import build_model_from_cfg, fuse_model
from phase2.quant_hardening import (
    PoTQuantAct,
    PoTQuantConv2d,
    PoTQuantLinear,
    _PoTOutHook,
    calibrate_pot_qat,
    iter_pot_observers,
    run_pot_qat,
    unwrap_pot_qat,
    wrap_pot_qat,
)
from phase2.trainer import (
    STAGES,
    TRIVIAL_AUG_EXCLUDED_OPS,
    TRIVIAL_AUG_OPS,
    AugConfig,
    ModelEMA,
    anneal_lr_at,
    crop_flip,
    cutmix_batch,
    kd_loss,
    lr_at_epoch,
    make_aug_generator,
    train_recipe_v2,
    trivial_augment_cifar,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TinyNet(nn.Module):
    def __init__(self, bn: bool = False):
        super().__init__()
        self.cfg = {"tiny": True, "bn": bn}
        layers: list[nn.Module] = [nn.Conv2d(3, 8, 3, padding=1, bias=True)]
        if bn:
            layers.append(nn.BatchNorm2d(8))
        layers += [nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 100)]
        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


def _tiny(bn: bool = False) -> TinyNet:
    torch.manual_seed(0)
    return TinyNet(bn=bn)


def _data(n_train: int = 64, n_val: int = 40, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    xtr = torch.randn(n_train, 3, 32, 32, generator=g)
    ytr = torch.randint(0, 100, (n_train,), generator=g)
    xva = torch.randn(n_val, 3, 32, 32, generator=g)
    yva = torch.randint(0, 100, (n_val,), generator=g)
    return xtr, ytr, xva, yva


def _fit(run_dir: Path, **kw):
    xtr, ytr, xva, yva = _data()
    base = dict(
        run_dir=run_dir,
        run_name="t",
        xtr=xtr,
        ytr=ytr,
        xva_eval=xva,
        yva_eval=yva,
        bs=32,
        warmup_epochs=0,
        val_every=1,
        eval_every=1,
        checkpoint_every=2,
        cutout_size=0,
        randaug_prob=0.0,
        log=lambda m: None,
    )
    base.update(kw)
    return train_recipe_v2(**base)


# ---------------------------------------------------------------------------
# CutMix + KD
# ---------------------------------------------------------------------------


class _RecStudent(TinyNet):
    seen: list[torch.Tensor] = []

    def forward(self, x):
        if self.training:
            _RecStudent.seen.append(x.detach().clone())
        return super().forward(x)


class _RecTeacher(TinyNet):
    seen: list[torch.Tensor] = []

    def forward(self, x):
        _RecTeacher.seen.append(x.detach().clone())
        return super().forward(x)


@pytest.mark.parametrize("kd_mode", ["dkd", "logit_std"])
def test_cutmix_feeds_identical_batch_to_student_and_teacher(tmp_path, kd_mode):
    _RecStudent.seen, _RecTeacher.seen = [], []
    teacher = _RecTeacher().eval()
    _fit(
        tmp_path,
        init_model=_RecStudent(),
        teacher_model=teacher,
        epochs=1,
        cutmix_prob=1.0,
        kd_mode=kd_mode,
        padding_mode="reflect",
        trivial_aug=True,
        lr=0.05,
    )
    assert len(_RecStudent.seen) == len(_RecTeacher.seen) == 2
    for s, t in zip(_RecStudent.seen, _RecTeacher.seen):
        assert torch.equal(s, t)


@pytest.mark.parametrize("kd_mode", ["dkd", "logit_std"])
def test_mixed_kd_loss_is_finite_with_finite_gradients(kd_mode):
    g = torch.Generator().manual_seed(1)
    s = torch.randn(16, 100, generator=g, requires_grad=True)
    t = torch.randn(16, 100, generator=g)
    ya = torch.randint(0, 100, (16,), generator=g)
    yb = torch.randint(0, 100, (16,), generator=g)
    loss = kd_loss(s, t, ya, mode=kd_mode, targets_b=yb, lam=0.7)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(s.grad).all()
    # lam == 1 must equal the unmixed loss exactly
    plain = kd_loss(s.detach(), t, ya, mode=kd_mode)
    same = kd_loss(s.detach(), t, ya, mode=kd_mode, targets_b=yb, lam=1.0)
    assert torch.allclose(plain, same, atol=1e-6)


def test_cutmix_lambda_is_exact_preserved_area():
    gen = make_aug_generator("cpu", 3)
    rng = np.random.RandomState(3)
    x = torch.arange(8, dtype=torch.float32).view(8, 1, 1, 1).expand(8, 3, 32, 32).contiguous()
    y = torch.arange(8)
    for _ in range(20):
        mixed, ya, yb, lam = cutmix_batch(x, y, gen, rng, alpha=0.5)
        # pixels still equal to the original sample are at least the preserved-area fraction lam
        preserved = (mixed == x).float().mean().item()
        assert preserved + 1e-6 >= lam
        assert 0.0 <= lam <= 1.0
        assert ya.shape == yb.shape == y.shape


# ---------------------------------------------------------------------------
# Augmentations
# ---------------------------------------------------------------------------


def _u8_like_batch(n: int = 64) -> torch.Tensor:
    g = torch.Generator().manual_seed(5)
    return datos.normalizar((torch.rand(n, 3, 32, 32, generator=g) * 255).to(torch.uint8))


def test_trivial_augment_is_shape_dtype_safe_and_bounded():
    x = _u8_like_batch()
    gen = make_aug_generator("cpu", 11)
    out = trivial_augment_cifar(x, gen, prob=1.0)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert torch.isfinite(out).all()
    mean = torch.tensor(datos.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(datos.STD).view(1, 3, 1, 1)
    pix = out * std + mean
    assert pix.min() >= -1e-4 and pix.max() <= 1.0 + 1e-4
    assert torch.equal(trivial_augment_cifar(x, make_aug_generator("cpu", 11), prob=0.0), x)


def test_trivial_augment_excludes_destructive_ops():
    assert set(TRIVIAL_AUG_OPS).isdisjoint(TRIVIAL_AUG_EXCLUDED_OPS)
    for bad in ("invert", "solarize", "hue", "color_jitter"):
        assert bad not in TRIVIAL_AUG_OPS
    assert "identity" in TRIVIAL_AUG_OPS


def test_reflect_padding_has_no_zero_borders():
    x = torch.full((64, 3, 32, 32), 7.0)
    reflect = crop_flip(x, make_aug_generator("cpu", 0), pad=4, padding_mode="reflect")
    zeros = crop_flip(x, make_aug_generator("cpu", 0), pad=4, padding_mode="zeros")
    assert not (reflect == 0).any()
    assert (zeros == 0).any()


def test_clean_config_disables_heavy_augmentations():
    full = AugConfig(padding_mode="reflect", cutout_size=8, trivial_aug=True, cutmix_prob=0.35, randaug_prob=0.2)
    clean = full.clean()
    assert not full.is_clean and clean.is_clean
    assert clean.padding_mode == "reflect" and clean.pad == 4


def test_anneal_epochs_use_clean_augmentation(tmp_path, monkeypatch):
    seen: list[bool] = []
    real = trainer.apply_train_augmentation

    def spy(x, y, gen, np_rng, aug):
        seen.append(aug.is_clean)
        return real(x, y, gen, np_rng, aug)

    monkeypatch.setattr(trainer, "apply_train_augmentation", spy)
    _fit(
        tmp_path,
        init_model=_tiny(),
        epochs=4,
        anneal_epochs=2,
        cutmix_prob=1.0,
        trivial_aug=True,
        cutout_size=8,
        lr=0.01,
    )
    per_epoch = 2  # 64 images, bs 32
    assert seen[: 2 * per_epoch] == [False] * (2 * per_epoch)
    assert seen[2 * per_epoch :] == [True] * (2 * per_epoch)


# ---------------------------------------------------------------------------
# Schedules, early stopping, checkpoint/resume
# ---------------------------------------------------------------------------


def test_lr_schedules():
    kw = dict(epochs=350, lr=0.2, warmup_epochs=5, eta_min=1e-5)
    assert lr_at_epoch(1, **kw) == pytest.approx(0.04)
    assert lr_at_epoch(5, **kw) == pytest.approx(0.2)
    assert lr_at_epoch(350, **kw) < 1e-3
    assert lr_at_epoch(200, **kw) > lr_at_epoch(300, **kw)
    sg = lr_at_epoch(56, use_sgdr=True, sgdr_t0=50, **kw)
    assert sg == pytest.approx(0.2, rel=1e-3)  # restart right after the first period
    assert anneal_lr_at(0, 15, 5e-3, 1e-5) == pytest.approx(5e-3)
    assert anneal_lr_at(14, 15, 5e-3, 1e-5) == pytest.approx(1e-5)


def _static_fit(run_dir: Path, **kw):
    return _fit(
        run_dir,
        init_model=_tiny(bn=False),
        lr=0.0,
        wd=0.0,
        eta_min=0.0,
        epochs=12,
        anneal_epochs=3,
        early_stop=True,
        early_stop_patience=2,
        **kw,
    )


def test_early_stop_waits_for_min_epoch(tmp_path):
    res = _static_fit(tmp_path, early_stop_min_epoch=100)
    assert res["early_stopped"] is False
    assert max(h["epoch"] for h in res["history"]) == 12


def test_early_stop_hands_off_to_annealing(tmp_path):
    res = _static_fit(tmp_path, early_stop_min_epoch=3)
    assert res["early_stopped"] is True
    assert res["stop_epoch"] == 4
    assert res["anneal_start_epoch"] == 5
    stages = {h["epoch"]: h["stage"] for h in res["history"]}
    assert max(stages) == 7  # stop epoch + anneal_epochs
    assert all(stages[e] == "main" for e in range(1, 5))
    assert all(stages[e] == "anneal" for e in range(5, 8))
    ck = torch.load(tmp_path / "t.checkpoint.pth", map_location="cpu", weights_only=True)
    assert ck["stage"] == "done" and ck["stage"] in STAGES
    assert (tmp_path / "t.best_ema_fp32.pth").is_file()


def test_checkpoint_resume_restores_state_deterministically(tmp_path):
    kw = dict(
        epochs=4,
        anneal_epochs=1,
        cutmix_prob=0.5,
        trivial_aug=True,
        padding_mode="reflect",
        lr=0.05,
        checkpoint_every=2,
    )
    ref_dir, run_dir = tmp_path / "ref", tmp_path / "run"
    _fit(ref_dir, init_model=_tiny(bn=True), **kw)

    class Crash(RuntimeError):
        pass

    def crash_at_epoch_3(msg: str) -> None:
        if "ep   3/" in msg:
            raise Crash(msg)

    with pytest.raises(Crash):
        _fit(run_dir, init_model=_tiny(bn=True), log=crash_at_epoch_3, **kw)

    ck = torch.load(run_dir / "t.checkpoint.pth", map_location="cpu", weights_only=True)
    assert ck["epoch"] == 2 and ck["stage"] in STAGES
    assert ck["ema_updates"] == 2 * 2  # 2 epochs x 2 batches
    assert ck["best_ema_acc"] >= 0.0
    for key in ("torch", "cuda", "numpy", "random", "aug_generator"):
        assert key in ck["rng"]

    _fit(run_dir, init_model=_tiny(bn=True), **kw)

    fin_ref = torch.load(ref_dir / "t.checkpoint.pth", map_location="cpu", weights_only=True)
    fin_run = torch.load(run_dir / "t.checkpoint.pth", map_location="cpu", weights_only=True)
    assert fin_run["epoch"] == fin_ref["epoch"] == 4 and fin_run["stage"] == "done"
    assert fin_run["ema_updates"] == fin_ref["ema_updates"]
    assert fin_run["best_ema_acc"] == fin_ref["best_ema_acc"]
    for k, v in fin_ref["model"].items():
        assert torch.allclose(v.float(), fin_run["model"][k].float(), atol=1e-6), k
    ref_loss = [h["train_loss"] for h in fin_ref["history"]]
    run_loss = [h["train_loss"] for h in fin_run["history"]]
    assert ref_loss == pytest.approx(run_loss, abs=1e-5)


# ---------------------------------------------------------------------------
# PoT-QAT v2
# ---------------------------------------------------------------------------


def _residual_fused_model() -> nn.Module:
    cfg = {
        "stem": [8, "conv_s1"],
        "act": "relu",
        "stages": [["basic", 8, 1, 1], ["dws", 16, 1, 2]],
        "head": None,
    }
    torch.manual_seed(0)
    m = build_model_from_cfg(cfg).eval()
    fused, _ = fuse_model(m, verify=True)
    return fused


def test_pot_observers_do_not_mutate_act_max_in_eval():
    torch.manual_seed(0)
    model = wrap_pot_qat(_residual_fused_model(), quantize_aux_ops=True)
    xc = torch.randn(32, 3, 32, 32)
    calibrate_pot_qat(model, xc)
    obs = iter_pot_observers(model)
    assert obs and all(bool(o.initialized) for o in obs)
    assert any(k.endswith("initialized") for k in model.state_dict())
    before = [o.act_max.clone() for o in obs]
    model.eval()
    for _ in range(3):
        model(torch.randn(8, 3, 32, 32) * 3.0)
    after = [o.act_max.clone() for o in obs]
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    model.train()
    model(torch.randn(8, 3, 32, 32) * 3.0)
    assert any(not torch.equal(a, o.act_max) for a, o in zip(before, obs))


def test_unwrap_pot_qat_removes_wrappers_and_hooks():
    fused = _residual_fused_model()
    wrapped = wrap_pot_qat(fused, quantize_aux_ops=True)
    assert any(isinstance(m, PoTQuantAct) for m in wrapped.modules())
    assert any(isinstance(h, _PoTOutHook) for m in wrapped.modules() for h in m._forward_hooks.values())
    plain = unwrap_pot_qat(wrapped)
    for m in plain.modules():
        assert not isinstance(m, (PoTQuantAct, PoTQuantConv2d, PoTQuantLinear))
        assert not any(isinstance(h, _PoTOutHook) for h in m._forward_hooks.values())
        assert "_pot_out_q" not in m._modules
    assert not any("act_max" in k or "initialized" in k for k in plain.state_dict())
    x = torch.randn(4, 3, 32, 32)
    assert torch.allclose(plain(x), fused(x), atol=1e-6)


def test_run_pot_qat_evaluates_epoch0_and_keeps_floor():
    torch.manual_seed(0)
    fused = _residual_fused_model()
    xtr, ytr, xva, yva = _data(64, 40)
    xcal = torch.randn(64, 3, 32, 32)
    qat, info = run_pot_qat(
        fused,
        xtr,
        ytr,
        xva,
        yva,
        x_calib=xcal,
        epochs=2,
        bs=32,
        warmup_epochs=1,
        quantize_aux_ops=True,
        log=lambda m: None,
    )
    assert info["history"][0]["epoch"] == 0
    assert info["best_qat_val_acc"] >= info["epoch0_val_acc"]
    assert info["floor_preserved"] is True
    assert len(info["history"]) == 3
    assert not any(isinstance(m, (PoTQuantAct, PoTQuantConv2d, PoTQuantLinear)) for m in qat.modules())


def test_model_ema_copies_observer_buffers_without_averaging():
    m = wrap_pot_qat(_residual_fused_model())
    ema = ModelEMA(m, decay=0.9, copy_keys=("act_max", "initialized"))
    for o in iter_pot_observers(m):
        o.act_max.fill_(8.0)
        o.initialized.fill_(True)
    ema.update(m)
    for o in iter_pot_observers(ema.ema):
        assert float(o.act_max) == 8.0 and bool(o.initialized)


# ---------------------------------------------------------------------------
# Runner and Rule 1
# ---------------------------------------------------------------------------


def test_run_config_validation_and_capacity_presets():
    with pytest.raises(ValueError):
        colab_runner.RunConfig.for_spec("EXP-01", epochs=100).validate()
    colab_runner.RunConfig.for_spec("EXP-01", epochs=100, allow_short=True).validate()
    oro = colab_runner.RunConfig.for_spec("EXP-06a", cutmix_prob=0.35)
    assert oro.cutmix_prob == 0.0 and oro.kd_mode == "logit_std" and oro.warnings
    kept = colab_runner.RunConfig.for_spec("EXP-06a", cutmix_prob=0.35, enforce_preset=False)
    assert kept.cutmix_prob == 0.35 and kept.warnings
    with pytest.raises(ValueError):
        colab_runner.RunConfig.for_spec("nope")


def test_select_winner_prefers_higher_int8_then_fp32():
    a = {"acc_int8": 0.64, "acc_float": 0.65}
    assert colab_runner.select_winner(a, None) == "ptq0"
    assert colab_runner.select_winner(a, {"acc_int8": 0.65, "acc_float": 0.60}) == "qat"
    assert colab_runner.select_winner(a, {"acc_int8": 0.63, "acc_float": 0.70}) == "ptq0"
    assert colab_runner.select_winner(a, {"acc_int8": 0.64, "acc_float": 0.66}) == "qat"
    assert colab_runner.select_winner(a, {"acc_int8": 0.64, "acc_float": 0.65}) == "ptq0"


def test_exp01_variants_resolve_to_expected_widths():
    for spec, c3 in (("EXP-01", 112), ("EXP-01-c3_96", 96), ("EXP-01-c3_80", 80)):
        rc = colab_runner.RunConfig.for_spec(spec)
        assert colab_runner.resolve_cfg(rc)["stages"][2][1] == c3


@pytest.mark.parametrize("module", ["trainer.py", "colab_runner.py", "splits.py", "quant_hardening.py"])
def test_training_code_never_reads_the_test_split(module):
    src = (REPO_ROOT / "phase2" / module).read_text(encoding="utf-8")
    assert "cargar_splits" not in src
    assert not re.search(r"""\[\s*["']test["']\s*\]""", src)
    assert "_cargar(False" not in src


def test_train_val_loader_shapes_if_cache_present():
    if not (datos.DATASETS_DIR / "cifar100.npz").is_file():
        pytest.skip("CIFAR-100 cache not available")
    from phase2.splits import load_train_val_uint8

    sp = load_train_val_uint8()
    assert tuple(sp["train"][0].shape) == (45000, 3, 32, 32)
    assert tuple(sp["val"][0].shape) == (5000, 3, 32, 32)


# ---------------------------------------------------------------------------
# Notebook
# ---------------------------------------------------------------------------

NOTEBOOK = REPO_ROOT / "notebooks" / "entrenamiento_colab.ipynb"
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")


def _cells():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def test_notebook_is_valid_nbformat():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(str(NOTEBOOK), as_version=4)
    nbformat.validate(nb)


def test_notebook_has_no_emojis_and_fixed_bugs():
    cells = _cells()
    full = "\n".join("".join(c["source"]) for c in cells)
    assert not _EMOJI.search(full)
    assert "---no-deps" not in full
    ids = [c.get("id") for c in cells]
    assert ids.index("sec-7-static-header") < ids.index("sec-7-static-code")
    assert "REPO_BRANCH =" in full
    assert "EPOCAS >= 250" in full or "EPOCAS < 250" in full


def test_notebook_delegates_to_repo_modules_and_never_loads_test():
    full = "\n".join("".join(c["source"]) for c in _cells() if c["cell_type"] == "code")
    assert "colab_runner" in full
    assert "cargar_splits" not in full
    assert not re.search(r"""\[\s*["']test["']\s*\]""", full)
    assert "def train" not in full and "loss.backward" not in full
