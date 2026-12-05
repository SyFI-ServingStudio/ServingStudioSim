"""Wide gated projections need more than 64 readiness bits in DeepGEMM."""
from profiling.db.registry import find_kernel_profiler_spec
from profiling.exec.env import container_image, container_python


def test_wide_mega_moe_selects_patched_image_for_the_whole_chunk(monkeypatch):
    monkeypatch.delenv("VIBESIM_PROFILE_IMAGES", raising=False)
    profiler = find_kernel_profiler_spec("mega_moe", "deepgemm_sm100")
    narrow = {"intermediate_size": 4096}
    wide = {"intermediate_size": 5120}
    assert profiler.env_for_specs([narrow]) == "deepinfer_env"
    env = profiler.env_for_specs([narrow, wide])
    assert container_image(env) == "localhost/vibesim-profiler-deepinfer:2c7a71d2b5a109a7-m4moe"
    assert container_python(env) == container_python("deepinfer_env")
