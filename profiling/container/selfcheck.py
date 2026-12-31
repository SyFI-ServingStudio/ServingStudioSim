"""An image's build-time check: its interpreter loads every runner its envs serve,
and the installed engines have every name those runners use (`runner_names`).

    python -m profiling.container.selfcheck ENV [ENV ...]

Runs without a GPU, on the source copy baked into the image; a worker loads the
same runners, from the checkout's overlay, at run time.
"""

from __future__ import annotations

import sys

from profiling.container.runner_names import missing_names
from profiling.db.registry import iter_kernel_profiler_specs
from profiling.exec.env import ENV_REGISTRY


def main(envs: list[str]) -> int:
    if not envs:
        print("usage: python -m profiling.container.selfcheck ENV [ENV ...]", file=sys.stderr)
        return 2
    if unknown := [env for env in envs if env not in ENV_REGISTRY]:
        print(f"unknown profile envs: {' '.join(unknown)}", file=sys.stderr)
        return 1
    loaded = 0
    broken = 0
    for spec in iter_kernel_profiler_specs():
        if (spec.subprocess_env or "default_env") in envs:
            spec.runner_ref.load()
            loaded += 1
            missing = missing_names(spec.runner_ref.module_name, spec.runner_ref.function_name)
            broken += bool(missing)
            for problem in missing:
                print(f"{spec.kernel_kind}/{spec.backend}: {problem}", file=sys.stderr)
    if not loaded:
        # An engine that so far only serves captures.
        print(f"no backend runs in {' '.join(envs)} yet")
        return 0
    if broken:
        print(f"{broken} of {loaded} runners use names this image does not have", file=sys.stderr)
        return 1
    print(f"{loaded} runners load in {' '.join(envs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
