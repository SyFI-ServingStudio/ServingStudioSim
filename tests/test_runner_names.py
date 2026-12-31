"""`profiling.container.runner_names` against a small engine and runners written here."""

import importlib
import sys

import pytest

ENGINE = """
def scale(x, factor): return x
class LazyAnnotations(type):
    @property
    def __signature__(cls): raise NameError("OnlyForTheTypeChecker")
class Inputs(metaclass=LazyAnnotations): ...
def _flag(): return False
if _flag():
    def needs_a_gpu(): ...
"""

RUNNER = """
{module_level}
def helper():
    {helper}
def unrelated():
    from toy_engine.ops import renamed_long_ago
def run(**kwargs):
    helper()
"""


@pytest.fixture
def missing(tmp_path, monkeypatch):
    """What a runner with this text in `helper` (which the registered `run` calls) lacks."""
    (tmp_path / "toy_engine").mkdir()
    (tmp_path / "toy_engine" / "__init__.py").write_text("")
    (tmp_path / "toy_engine" / "ops.py").write_text(ENGINE)
    monkeypatch.syspath_prepend(str(tmp_path))
    from profiling.container import runner_names

    def check(helper, module_level=""):
        (tmp_path / "toy_runner.py").write_text(
            RUNNER.format(helper=helper.replace("\n", "\n    "), module_level=module_level)
        )
        importlib.invalidate_caches()
        for cached in (
            runner_names._source,
            runner_names._resolve,
            runner_names._installed,
            runner_names._bound_names,
        ):
            cached.cache_clear()
        return runner_names.missing_names("toy_runner", "run")

    yield check
    for name in [name for name in sys.modules if name.startswith("toy_")]:
        del sys.modules[name]


@pytest.mark.parametrize(
    "helper, problem",
    [
        ("from toy_engine.ops import renamed", "toy_engine.ops has no renamed"),
        ("import toy_engine.moved", "no module toy_engine.moved"),
        ("from toy_engine import ops\nops.renamed()", "toy_engine.ops has no renamed"),
        (
            "from toy_engine import ops\nops.scale(1, factor=2, extra=3)",
            "unexpected keyword argument 'extra'",
        ),
        ("from toy_engine.ops import scale\nscale(1)", "missing a required argument: 'factor'"),
        (
            "try:\n    from toy_engine.ops import renamed\nexcept ImportError:\n    raise",
            "toy_engine.ops has no renamed",
        ),
    ],
)
def test_a_name_the_engine_does_not_have_is_reported(missing, helper, problem):
    found = missing(helper)
    assert len(found) == 1 and problem in found[0], found


@pytest.mark.parametrize(
    "helper",
    [
        "from toy_engine import ops\nops.scale(1, factor=2)",
        "from toy_engine.ops import needs_a_gpu",
        "from toy_engine.ops import Inputs\nInputs(rows=1)",
        "from an_engine_of_another_image import anything",
        "try:\n    from toy_engine.ops import renamed\nexcept ImportError:\n    renamed = None",
        "from toy_engine import ops\nif hasattr(ops, 'renamed'):\n    ops.renamed()",
    ],
)
def test_what_the_runner_can_do_without_is_not_reported(missing, helper):
    assert missing(helper) == []


def test_imports_at_module_level_count(missing):
    assert "has no renamed" in missing("pass", module_level="from toy_engine.ops import renamed")[0]
