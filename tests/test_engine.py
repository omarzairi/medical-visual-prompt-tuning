import torch
from torch.utils.data import DataLoader, TensorDataset

from data.common import TASKS
from training.engine import compute_loss, param_groups, round_robin


def _loader(n_batches: int) -> DataLoader:
    return DataLoader(TensorDataset(torch.zeros(n_batches * 2, 1)), batch_size=2)


def test_round_robin_interleaves_tasks_up_to_shortest_loader():
    loaders = {0: _loader(3), 1: _loader(5), 2: _loader(4)}
    assert [task for task, _ in round_robin(loaders)] == [0, 1, 2] * 3


def test_round_robin_steps_per_task_cycles_short_loaders():
    loaders = {0: _loader(1), 2: _loader(4)}
    assert [task for task, _ in round_robin(loaders, steps_per_task=3)] == [0, 2] * 3


def test_round_robin_single_task_is_a_plain_loop():
    assert len(list(round_robin({2: _loader(4)}))) == 4


def test_bce_for_multilabel_task():
    logits = torch.zeros(2, 14)
    labels = torch.zeros(2, 14)
    loss = compute_loss(logits, labels, TASKS["chestxray14"])
    assert torch.isclose(loss, torch.log(torch.tensor(2.0)))


def test_weighted_cross_entropy_for_multiclass_task():
    logits = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    labels = torch.tensor([0, 1])
    unweighted = compute_loss(logits, labels, TASKS["ham10000"])
    weighted = compute_loss(logits, labels, TASKS["ham10000"], class_weight=torch.tensor([1.0, 3.0]))
    assert torch.isclose(unweighted, torch.log(torch.tensor(2.0)))
    assert torch.isclose(weighted, unweighted)  # equal logits -> same per-sample loss, weights normalise out


def _toy_model():
    model = torch.nn.Module()
    model.backbone = torch.nn.Linear(2, 2)
    model.head = torch.nn.Linear(2, 2)
    return model


def test_param_groups_single_group_by_default():
    groups = param_groups(_toy_model(), lr=1e-3)
    assert len(groups) == 1 and len(groups[0]["params"]) == 4 and groups[0]["lr"] == 1e-3


def test_param_groups_backbone_gets_its_own_rate():
    model = _toy_model()
    rest, backbone = param_groups(model, lr=1e-3, backbone_lr=1e-5)
    assert rest["lr"] == 1e-3 and {id(p) for p in rest["params"]} == {id(p) for p in model.head.parameters()}
    assert backbone["lr"] == 1e-5 and {id(p) for p in backbone["params"]} == {id(p) for p in model.backbone.parameters()}


def test_param_groups_skip_frozen_backbone():
    model = _toy_model()
    model.backbone.requires_grad_(False)
    groups = param_groups(model, lr=1e-3, backbone_lr=1e-5)
    assert len(groups) == 1 and groups[0]["lr"] == 1e-3


class _FixedLogits(torch.nn.Module):
    """forward(x, task_id) -> the first 7 values of each image, as logits."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, task_id):
        return x.flatten(1)[:, :7] + self.dummy


def test_evaluate_can_return_the_predictions_in_dataset_order():
    from training.engine import evaluate

    images = torch.randn(10, 3, 4, 4)
    labels = torch.arange(10) % 7
    loader = DataLoader(TensorDataset(images, labels, torch.full((10,), 2)), batch_size=4)
    predictions = {}
    metrics = evaluate(_FixedLogits(), {2: loader}, torch.device("cpu"), predictions=predictions)
    logits, y = predictions["ham10000"]
    torch.testing.assert_close(torch.from_numpy(logits), images.flatten(1)[:, :7])
    assert y.tolist() == labels.tolist()
    assert set(metrics["ham10000"]) >= {"macro_f1", "accuracy"}
