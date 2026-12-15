import torch
from torch.utils.data import DataLoader, TensorDataset

from data.common import TASKS
from training.engine import compute_loss, round_robin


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
