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
    assert kw["resume"] is None and kw["amp_dtype"] == "fp16"


def test_train_kwargs_resume_and_cpu():
    kw = tba.train_kwargs(RECIPE, Path("a"), Path("b"), Path("b/last.ckpt"), cpu=True)
    assert kw["resume"] == str(Path("b/last.ckpt")) and kw["amp_dtype"] is None
    assert (
        tba.train_kwargs(RECIPE, Path("a"), Path("b"), None, False, seed=1)["seed"] == 1
    )


def test_recipe_check_accepts_b_and_refuses_what_the_arm_cannot_follow():
    tc = RECIPE["train_config"]
    tba.check_recipe(RECIPE, tc)  # the default drop (100) comes after epoch 19
    for change, needle in (
        ({"lr_scheduler_kwargs": {"lr_drop": 10}}, "drops at epoch 10"),
        ({"lr_scheduler": "cosine"}, "schedule"),
        ({"warmup_epochs": 1.0}, "warmup"),
        ({"checkpoint_interval": 1}, "last.ckpt"),
    ):
        bad = {**RECIPE, "train_config": {**tc, **change}}
        with pytest.raises(SystemExit, match=needle):
            tba.check_recipe(bad, tc)
    with pytest.raises(SystemExit, match="not in the recipe"):
        tba.check_recipe(RECIPE, list(tc) + ["new_setting"])


def test_end_ema_must_be_stamped_with_the_finished_epoch_count():
    # rfdetr stamps last_ema.pth in on_fit_end, when Lightning counts all 19 epochs as done
    assert tba.check_end_ema({"epoch": 19}) == 19
    for bad in ({"epoch": 18}, {}, None):
        with pytest.raises(SystemExit):
            tba.check_end_ema(bad)


def test_a_run_directory_is_only_re_entered_by_the_same_arm():
    digests = {"train": "a", "valid": "b", "test": "c"}
    prov = {
        "recipe_source": {"sha256": "r"},
        "pretrain": {"sha256": "p"},
        "dataset": {"dir": "D:/arm", "coco_sha256": digests},
    }
    tba.check_same_run({"starts": []}, "r", "p", digests)
    tba.check_same_run(prov, "r", "p", digests)
    with pytest.raises(SystemExit, match="another run"):
        tba.check_same_run(prov, "r", "p", {**digests, "train": "other"})
    with pytest.raises(SystemExit, match="another run"):
        tba.check_same_run(prov, "r", "p", digests, seed=1)
    tba.check_same_run({**prov, "overrides": {"seed": 1}}, "r", "p", digests, seed=1)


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


def test_precision_check_pairs_detections_by_iou_not_query_index():
    import numpy as np

    # two detections whose query slots swap between runs: by index they differ completely
    ref_s = np.array([[0.9, 0.5, 0.01]])
    ref_b = np.array(
        [[[0.2, 0.2, 0.1, 0.1], [0.7, 0.7, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1]]]
    )
    s = np.array([[0.49, 0.91, 0.01]])
    b = np.array([[[0.7, 0.7, 0.1, 0.1], [0.2, 0.2, 0.1, 0.101], [0.5, 0.5, 0.1, 0.1]]])
    d_s, d_b = tba.matched_diffs(ref_s, ref_b, s, b, 0.3, 512)
    assert len(d_s) == 2 and max(d_s) < 0.02 and max(d_b) < 0.6  # 0.001 x 512 px
    # a detection the other run lost entirely is paired with what overlaps most and shows the change
    s_lost = np.array([[0.01, 0.91, 0.01]])
    d_s, _ = tba.matched_diffs(ref_s, ref_b, s_lost, b, 0.3, 512)
    assert max(d_s) > 0.4
