import pytest


def test_compare_methods_is_a_team_todo():
    from experiments.compare_methods import build_results_table
    with pytest.raises(NotImplementedError, match="compare_methods.py"):
        build_results_table("runs")