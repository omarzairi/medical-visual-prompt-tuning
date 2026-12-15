import pytest
import torch

from evaluation import interpretability


@pytest.mark.parametrize("call", [
    lambda: interpretability.attention_rollout(None, None, 0),
    lambda: interpretability.gradcam(None, None, 0),
    lambda: interpretability.mask_overlap_score(torch.zeros(2, 2), torch.zeros(2, 2)),
])
def test_interpretability_functions_are_team_todos(call):
    with pytest.raises(NotImplementedError, match="interpretability.py"):
        call()


def test_compare_methods_is_a_team_todo():
    from experiments.compare_methods import build_results_table
    with pytest.raises(NotImplementedError, match="compare_methods.py"):
        build_results_table("runs")
