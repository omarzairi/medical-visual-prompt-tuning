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


# --- multi-task sampling (how many batches of each task per epoch) and loss weights -------------------

def test_task_schedule_equal_is_plain_round_robin():
    from training.engine import task_schedule

    assert task_schedule({0: 100, 1: 10, 2: 50}, steps_per_task=3, sampling="equal") == [0, 1, 2] * 3


def test_task_schedule_keeps_the_epoch_length_of_equal_sampling():
    from training.engine import task_schedule

    sizes = {0: 80, 1: 10, 2: 10}
    for sampling in ("equal", "sqrt", "proportional"):
        assert len(task_schedule(sizes, steps_per_task=10, sampling=sampling)) == 30


def test_task_schedule_proportional_follows_dataset_size():
    from training.engine import task_schedule

    schedule = task_schedule({0: 80, 1: 10, 2: 10}, steps_per_task=10, sampling="proportional")
    assert [schedule.count(t) for t in (0, 1, 2)] == [24, 3, 3]


def test_task_schedule_sqrt_softens_the_size_gap():
    from training.engine import task_schedule

    schedule = task_schedule({0: 400, 1: 100, 2: 100}, steps_per_task=4, sampling="sqrt")
    assert [schedule.count(t) for t in (0, 1, 2)] == [6, 3, 3]


def test_task_schedule_gives_every_task_at_least_one_batch():
    from training.engine import task_schedule

    schedule = task_schedule({0: 100_000, 1: 1, 2: 1}, steps_per_task=1, sampling="proportional")
    assert sorted(set(schedule)) == [0, 1, 2] and len(schedule) == 3


def test_task_schedule_spreads_small_tasks_over_the_epoch():
    from training.engine import task_schedule

    schedule = task_schedule({0: 80, 1: 10, 2: 10}, steps_per_task=10, sampling="proportional")
    assert {1, 2} <= set(schedule[:12]) and {1, 2} <= set(schedule[-12:])


def test_task_schedule_rejects_unknown_sampling():
    import pytest
    from training.engine import task_schedule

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
