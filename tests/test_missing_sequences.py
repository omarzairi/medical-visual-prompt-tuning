import json

import numpy as np
import pytest
import torch
from PIL import Image

from data.brats_loader import SEQUENCE_SETS, KeepSequences, SequenceDropout, preprocess
from experiments import missing_sequences
from experiments.missing_sequences import summarise, to_markdown
from experiments.run_ablations import plan
from test_brats import write_raw
from training import train
from training.config import load_config

IMAGE = Image.fromarray(np.full((6, 6, 3), 9, np.uint8))


def kept(image):
    return tuple(np.asarray(image).max(axis=(0, 1)) > 0)


def test_every_non_empty_set_of_sequences_exists_once_with_the_full_one_first():
    assert len(set(SEQUENCE_SETS)) == 7 and SEQUENCE_SETS[0] == ("flair", "t1ce", "t2") and () not in SEQUENCE_SETS


def test_keep_sequences_blanks_the_right_channels():
    assert kept(KeepSequences(("t1ce",))(IMAGE)) == (False, True, False)
    assert kept(KeepSequences(("flair", "t2"))(IMAGE)) == (True, False, True)


def test_dropout_hides_something_at_the_requested_rate_and_never_everything():
    torch.manual_seed(0)
    results = [kept(SequenceDropout(0.5)(IMAGE)) for _ in range(600)]
    assert all(any(r) for r in results) and len(set(results)) == 7
    assert 0.42 < np.mean([not all(r) for r in results]) < 0.58
    assert all(all(kept(SequenceDropout(0.0)(IMAGE))) for _ in range(20))


def test_config_and_study():
    config = "configs/h2_single_brats2020.yaml"
    assert load_config(config).sequence_dropout == 0
    assert load_config(config, ["sequence_dropout=0.5"]).sequence_dropout == 0.5
    with pytest.raises(ValueError):
        load_config(config, ["sequence_dropout=1.5"])
    runs = plan("sequences", [42])
    assert [r.name for r in runs] == ["h2_single_brats2020_s42", "seq_dropout_brats2020_s42"]
    assert runs[0].config == runs[1].config and "sequence_dropout=0.5" in runs[1].overrides


def test_table_is_the_mean_over_seeds(tmp_path):
    scores = {"h2_single_brats2020_s42": 0.6, "h2_single_brats2020_s43": 0.8, "seq_dropout_brats2020_s42": 0.9}
    for name, values in scores.items():
        (tmp_path / name).mkdir()
        rows = [{"kept": list(s), "auc": values, "balanced_accuracy": 0.5} for s in SEQUENCE_SETS]
        (tmp_path / name / "missing_sequences.json").write_text(json.dumps(rows))
    summary = summarise(tmp_path)
    assert summary["h2_single_brats2020"][("flair",)] == pytest.approx((0.7, 0.1)) and len(summary) == 2
    assert "| FLAIR | 0.700 ± 0.100 | 0.900 ± 0.000 |" in to_markdown(summary)


def test_train_both_runs_then_compare_them(tmp_path):
    root = preprocess(write_raw(tmp_path / "raw"), tmp_path / "ready")
    for name, dropout in (("h2_single_brats2020_s42", 0), ("seq_dropout_brats2020_s42", 0.5)):
        train.main(["--config", "configs/h2_single_brats2020.yaml", "--set", "backbone=vit_tiny_patch16_224",
                    "pretrained=false", "image_size=32", "batch_size=8", "num_workers=0", "epochs=1",
                    "max_steps_per_epoch=1", "splits_dir=null", f"run_name={name}", f"sequence_dropout={dropout}",
                    f"output_dir={tmp_path.as_posix()}", f"data_root.brats2020={root.as_posix()}"])
    table = missing_sequences.main(["--runs", str(tmp_path), "--splits-dir", str(tmp_path), "--num-workers", "0"])
    assert table.count("±") == 1 + 7 * 2 and "FLAIR + T1ce + T2" in table
    assert (tmp_path / "missing_sequences.md").exists()
