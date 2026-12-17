import json

import numpy as np
import pytest
import torch

from experiments.xai_brats import load_trained_model, save_figure, score_slices, summarise, tumour_slices
from models import build_model

TINY = "vit_tiny_patch16_224"


class FakeBraTS:
    """Mimics BraTS2020SliceDataset: (image, label, 1) items and mask(i); every other slice has a tumour."""

    def __init__(self, n=6, size=32):
        g = torch.Generator().manual_seed(0)
        self.images = torch.randn(n, 3, size, size, generator=g)
        self.masks = np.zeros((n, 48, 48), dtype=np.uint8)      # masks at another size than the images
        self.masks[::2, 10:30, 10:30] = 2

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.images[i], torch.tensor(i % 4), 1

    def mask(self, i):
        return self.masks[i]


@pytest.fixture
def models():
    torch.manual_seed(0)
    return {"vpt": build_model("vpt_deep", TINY, False, 32, (14, 4, 7), 2).eval(),
            "probe": build_model("linear_probe", TINY, False, 32, (14, 4, 7), 2).eval()}


def test_only_slices_with_tumour_are_scored():
    assert tumour_slices(FakeBraTS(), None) == [0, 2, 4]
    assert len(tumour_slices(FakeBraTS(), 2)) == 2


def test_scores_and_summary(models):
    data = FakeBraTS()
    scores = score_slices(models, data, tumour_slices(data, None))
    assert len(scores) == 2 * 3
    assert scores[["rollout_overlap", "gradcam_overlap"]].apply(lambda s: s.between(0, 1)).all().all()
    assert set(summarise(scores).index) == {"vpt", "probe"}


def test_figure_is_written(models, tmp_path):
    out = save_figure(models, FakeBraTS(), [0, 2], tmp_path / "fig.png")
    assert out.exists() and out.stat().st_size > 0


def test_load_trained_model_restores_the_trained_tensors(tmp_path):
    torch.manual_seed(1)
    trained = build_model("vpt_deep", TINY, False, 32, (14, 4, 7), 2)
    state = {n: p.detach().clone() for n, p in trained.named_parameters() if p.requires_grad}
    torch.save(state, tmp_path / "best.pt")
    config = {"method": "vpt_deep", "backbone": TINY, "pretrained": False, "image_size": 32, "n_prompts": 2}
    (tmp_path / "results.json").write_text(json.dumps({"config": config}))
    model, cfg = load_trained_model(tmp_path)
    assert cfg.method == "vpt_deep"
    torch.testing.assert_close(model.prompts[1], trained.prompts[1])


def test_load_trained_model_rejects_a_checkpoint_of_another_method(tmp_path):
    probe = build_model("linear_probe", TINY, False, 32, (14, 4, 7), 2)
    torch.save({n: p for n, p in probe.named_parameters() if p.requires_grad}, tmp_path / "best.pt")
    config = {"method": "vpt_deep", "backbone": TINY, "pretrained": False, "image_size": 32, "n_prompts": 2}
    (tmp_path / "results.json").write_text(json.dumps({"config": config}))
    with pytest.raises(ValueError, match="trained tensors"):
        load_trained_model(tmp_path)