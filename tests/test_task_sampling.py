"""Multi-task balancing: how many batches of each task per epoch, and per-task loss weights."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from data.common import TASKS
from training.engine import compute_loss, round_robin, task_schedule


def _loader(n_batches: int) -> DataLoader:
    return DataLoader(TensorDataset(torch.zeros(n_batches * 2, 1)), batch_size=2)


def test_task_schedule_equal_is_plain_round_robin():
    assert task_schedule({0: 100, 1: 10, 2: 50}, steps_per_task=3, sampling="equal") == [0, 1, 2] * 3


def test_task_schedule_keeps_the_epoch_length_of_equal_sampling():
    sizes = {0: 80, 1: 10, 2: 10}
    for sampling in ("equal", "sqrt", "proportional"):
        assert len(task_schedule(sizes, steps_per_task=10, sampling=sampling)) == 30


def test_task_schedule_proportional_follows_dataset_size():
    schedule = task_schedule({0: 80, 1: 10, 2: 10}, steps_per_task=10, sampling="proportional")
    assert [schedule.count(t) for t in (0, 1, 2)] == [24, 3, 3]


def test_task_schedule_sqrt_softens_the_size_gap():
    schedule = task_schedule({0: 400, 1: 100, 2: 100}, steps_per_task=4, sampling="sqrt")
    assert [schedule.count(t) for t in (0, 1, 2)] == [6, 3, 3]


def test_task_schedule_gives_every_task_at_least_one_batch():
    schedule = task_schedule({0: 100_000, 1: 1, 2: 1}, steps_per_task=1, sampling="proportional")
    assert sorted(set(schedule)) == [0, 1, 2] and len(schedule) == 3


def test_task_schedule_spreads_small_tasks_over_the_epoch():
    schedule = task_schedule({0: 80, 1: 10, 2: 10}, steps_per_task=10, sampling="proportional")
    assert {1, 2} <= set(schedule[:12]) and {1, 2} <= set(schedule[-12:])


def test_task_schedule_rejects_unknown_sampling():
    with pytest.raises(ValueError, match="sqrt"):
        task_schedule({0: 1}, steps_per_task=1, sampling="random")


def test_round_robin_follows_the_sampling_strategy():
    loaders = {0: _loader(8), 1: _loader(2)}
    tasks = [task for task, _ in round_robin(loaders, steps_per_task=5, sampling="proportional")]
    assert tasks.count(0) == 8 and tasks.count(1) == 2


def test_task_weight_scales_the_loss():
    task = TASKS["ham10000"]
    logits, labels = torch.randn(4, 7), torch.tensor([0, 1, 2, 3])
    torch.testing.assert_close(compute_loss(logits, labels, task, task_weight=2.5),
                               2.5 * compute_loss(logits, labels, task))
