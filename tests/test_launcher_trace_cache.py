"""The launcher prebuilds one trace cache per distinct trace before a sweep."""

import asyncio

from launcher import cache_build


def _params(trace, tags=("speculative",), log="logs/x/a"):
    return {
        "workload": {
            "trace_files": [trace],
            "input_file_format": "text-generation-session-execution-v2",
            "input_file_tags": list(tags),
        },
        "io": {"log_dir": log},
    }


def _run(monkeypatch, tmp_path, param_sets):
    built = []

    class Done:
        async def wait(self):
            return 0

    async def spawn(*argv, **kwargs):
        built.append(argv)
        return Done()

    monkeypatch.setattr(cache_build.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(cache_build, "binary_path", lambda build_type: tmp_path / "simulator")
    monkeypatch.setattr(cache_build, "_prebuild_log_dir", lambda base, params: tmp_path / "pre")
    monkeypatch.setattr(
        cache_build,
        "build_cli_command",
        lambda params, binary, path, subcommand: [str(binary), subcommand, str(path)],
    )
    asyncio.run(cache_build.prebuild_trace_caches(param_sets, "release", tmp_path))
    return built


def test_one_build_per_distinct_trace_and_schema(monkeypatch, tmp_path):
    monkeypatch.delenv("VIBESIM_TRACE_CACHE", raising=False)
    built = _run(
        monkeypatch,
        tmp_path,
        [
            _params("trace/a.csv", log="logs/x/1"),
            _params("trace/a.csv", log="logs/x/2"),
            _params("trace/a.csv", tags=("speculative", "dependency"), log="logs/x/3"),
            _params("trace/b.csv", log="logs/x/4"),
            {"io": {"log_dir": "logs/x/5"}},
        ],
    )
    assert len(built) == 3
    assert all(argv[1] == "build-trace-cache" for argv in built)


def test_turned_off_builds_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("VIBESIM_TRACE_CACHE", "off")
    assert _run(monkeypatch, tmp_path, [_params("trace/a.csv")]) == []


def test_rebuild_passes_the_flag(monkeypatch, tmp_path):
    monkeypatch.delenv("VIBESIM_TRACE_CACHE", raising=False)
    monkeypatch.setenv(cache_build.TRACE_CACHE_REBUILD_ENV, "1")
    built = _run(monkeypatch, tmp_path, [_params("trace/a.csv")])
    assert [argv[-1] for argv in built] == ["--rebuild"]
