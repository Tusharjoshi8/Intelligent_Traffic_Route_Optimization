import random

from evaluation.signal_algorithm_comparison import (
    ALGORITHMS,
    SignalProblem,
    _baseline,
    _make_scenarios,
    project_green_times,
)


def test_green_time_projection_satisfies_bounds_and_cycle_sum():
    green_times = project_green_times([-20, 12, 100, 25])

    assert min(green_times) >= 10
    assert max(green_times) <= 40
    assert abs(sum(green_times) - 104) < 1e-8


def test_all_signal_algorithms_use_budget_and_return_feasible_timings():
    scenario = _make_scenarios()[1]
    for algorithm in ALGORITHMS.values():
        problem = SignalProblem(scenario)
        result, history = algorithm(
            problem,
            random.Random(7),
            11,
            _baseline(),
        )

        assert problem.evaluations == 11
        assert len(history) == 11
        assert min(result["green_times"]) >= 10
        assert max(result["green_times"]) <= 40
        assert abs(sum(result["green_times"]) - 104) < 1e-8
        assert all(
            history[index] <= history[index - 1] + 1e-9
            for index in range(1, len(history))
        )
