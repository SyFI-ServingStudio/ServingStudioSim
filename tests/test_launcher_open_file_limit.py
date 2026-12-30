"""The launcher lifts its soft open-file limit to the hard limit (sweeps at --parallelism 200+)."""

import resource

from launcher.__main__ import _raise_open_file_limit


def test_soft_nofile_raised_to_hard():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(1024, hard), hard))
        _raise_open_file_limit()
        new_soft, new_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        assert new_hard == hard
        assert new_soft == (hard if hard != resource.RLIM_INFINITY else 1 << 20)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
