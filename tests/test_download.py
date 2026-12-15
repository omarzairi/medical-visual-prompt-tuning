from pathlib import Path

from data.download_datasets import DATASETS, kaggle_command, main


def test_every_dataset_has_links_and_license():
    for name, info in DATASETS.items():
        assert {"kaggle", "url", "license", "size"} <= set(info), name


def test_kaggle_command_ham():
    cmd = kaggle_command("ham10000", Path("data/raw"))
    assert cmd[:5] == ["kaggle", "datasets", "download", "-d", "kmader/skin-cancer-mnist-ham10000"]
    assert cmd[-1] == "--unzip"
    assert Path(cmd[cmd.index("-p") + 1]) == Path("data/raw/ham10000")


def test_kaggle_command_chest_sample():
    assert "nih-chest-xrays/sample" in kaggle_command("chestxray14", Path("d"), sample=True)


def test_kaggle_command_brats():
    assert "awsaf49/brats20-dataset-training-validation" in kaggle_command("brats2020", Path("d"))


def test_dry_run_prints_every_command_and_runs_nothing(capsys):
    assert main(["--dataset", "all", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("kaggle datasets download") == 3
