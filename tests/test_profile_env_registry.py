"""Every registered profiling backend names a profile env that exists.

A backend whose ``subprocess_env`` is not registered fails only when it is
profiled (``resolve_profile_env`` raises), long after the registry loaded:
six kinds kept naming ``vllm_upstream_fork_env`` after it was folded into
``vllm_env``.
"""

from __future__ import annotations

import pytest

from profiling.container.images import DERIVED_IMAGES, IMAGES, REPO_ROOT
from profiling.db.registry import iter_kernel_profiler_specs
from profiling.exec.env import ENV_REGISTRY, ProfileEnv, resolve_profile_env

_SPECS = list(iter_kernel_profiler_specs())


def _env(spec) -> str:
    return spec.subprocess_env or "default_env"


@pytest.mark.parametrize("spec", _SPECS, ids=lambda s: f"{s.kernel_kind}:{s.backend}")
def test_backend_env_is_registered_and_served_by_an_image(spec) -> None:
    env = _env(spec)
    assert env in ENV_REGISTRY or env in DERIVED_IMAGES, (
        f"{spec.kernel_kind}:{spec.backend} names unknown env {env!r}"
    )
    base = DERIVED_IMAGES[env]["base_env"] if env in DERIVED_IMAGES else env
    assert any(base in image.envs for image in IMAGES.values()), f"no image serves {base!r}"


@pytest.mark.parametrize("env", sorted(DERIVED_IMAGES))
def test_a_derived_image_can_be_built_from_this_checkout(env: str) -> None:
    build = REPO_ROOT / DERIVED_IMAGES[env]["build"]
    assert (build / "Dockerfile").is_file() and (build / "build.sh").is_file()


# A derived env exists only as an image, so the host runtime has none of them.
@pytest.mark.parametrize("env", sorted({_env(spec) for spec in _SPECS} & ENV_REGISTRY.keys()))
def test_backend_env_resolves_on_the_host_runtime(env: str, monkeypatch) -> None:
    monkeypatch.setenv("VIBESIM_PROFILE_RUNTIME", "host")
    assert isinstance(resolve_profile_env(env), ProfileEnv)
