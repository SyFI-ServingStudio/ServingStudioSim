"""`--order longest-first`: a sweep's runs launch largest estimated cost first."""

from launcher.sweep import estimated_run_cost, launch_longest_first


def _run(name, duration_ms, concurrency):
    return {"name": name, "workload": {"duration_ms": duration_ms, "max_concurrency": concurrency}}


def test_largest_runs_launch_first_and_ties_keep_their_order():
    runs = [
        _run("small", 1000.0, 128),
        _run("big", 1000.0, 2048),
        _run("tie_a", 2000.0, 256),
        _run("tie_b", 1000.0, 512),
        _run("unknown", 0.0, 0),
    ]
    order = [run["name"] for run in launch_longest_first(runs)]
    assert order == ["big", "tie_a", "tie_b", "small", "unknown"]


def test_cost_is_zero_without_a_workload():
    assert estimated_run_cost({}) == 0.0
    assert estimated_run_cost({"workload": {"duration_ms": "x", "max_concurrency": 4}}) == 0.0
