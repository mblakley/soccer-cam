"""EXP-HYB-07's trainer keeps detector B's recipe and changes only the arm's own settings."""

from pathlib import Path

import pytest

from training.cli import train_b_arm as tba

RECIPE = {
    "train_config": {
        "lr": 0.0001,
        "lr_encoder": 0.00015,
        "batch_size": 4,
        "grad_accum_steps": 4,
        "epochs": 40,
        "resume": None,
        "ema_decay": 0.993,
        "dataset_dir": "G:/old/tiles",
        "output_dir": "G:/old/out",
        "multi_scale": "per-batch",
        "amp_dtype": "auto",
        "early_stopping": True,
        "early_stopping_patience": 5,
        "seed": None,
        "lr_scheduler": "step",
        "lr_scheduler_kwargs": {},
        "warmup_epochs": 0.0,
    },
    "model_config": {
        "resolution": 512,
        "pretrain_weights": "C:/x.pth",
        "device": "cuda",
        "amp": True,
    },
    "model_config_type": "RFDETRSmallConfig",
}


def test_train_kwargs_keep_the_recipe_and_set_the_arm():
    kw = tba.train_kwargs(RECIPE, Path("D:/arm"), Path("D:/run"), None, cpu=False)
    for k, v in RECIPE["train_config"].items():
        if k not in tba.OVERRIDES:
            assert kw[k] == v, k
    assert kw["dataset_dir"] == str(Path("D:/arm")) and kw["output_dir"] == str(
        Path("D:/run")
    )
    assert kw["epochs"] == 19 and kw["early_stopping"] is False and kw["seed"] == 0
    assert kw["resume"] is None and kw["amp_dtype"] == "auto"


def test_train_kwargs_resume_and_cpu():
    kw = tba.train_kwargs(RECIPE, Path("a"), Path("b"), Path("b/last.ckpt"), cpu=True)
    assert kw["resume"] == str(Path("b/last.ckpt")) and kw["amp_dtype"] is None


def test_schedule_has_no_drop_within_the_arm():
    # 19 epochs follow B's first 19 only while the managed step schedule has not dropped
    tc = RECIPE["train_config"]
    assert tc["lr_scheduler"] == "step" and tc["warmup_epochs"] == 0.0
    assert tc["lr_scheduler_kwargs"].get("lr_drop", 100) > tba.EPOCHS


class _Cfg:
    def __init__(self, d):
        self._d = d

    def model_dump(self):
        return self._d


class _Model:
    def __init__(self, d):
        self.model_config = _Cfg(d)


def test_model_config_must_match_except_weights_and_device():
    ok = {
        "resolution": 512,
        "pretrain_weights": "D:/w.pth",
        "device": "cpu",
        "amp": True,
    }
    tba.check_model_config(_Model(ok), RECIPE)
    with pytest.raises(SystemExit):
        tba.check_model_config(_Model({**ok, "resolution": 560}), RECIPE)


def test_classes_are_checked_after_training_not_before():
    pre = {
        "resolution": 512,
        "pretrain_weights": "w",
        "device": "cpu",
        "amp": True,
        "num_classes": 90,
    }
    recipe = {**RECIPE, "model_config": {**RECIPE["model_config"], "num_classes": 1}}
    tba.check_model_config(_Model(pre), recipe, tba.MODEL_FREE + tba.SET_BY_TRAINING)
    with pytest.raises(SystemExit):
        tba.check_model_config(_Model(pre), recipe)
