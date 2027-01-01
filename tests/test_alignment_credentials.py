from __future__ import annotations

import pytest

from alignment.credentials import is_credential_name, readable_credentials
from alignment.profiler.engine_env import engine_environment


@pytest.mark.parametrize(
    "name",
    ["HF_TOKEN", "HUGGINGFACE_TOKEN", "VLLM_API_KEY", "VLLM_AUTHORIZATION", "NVIDIA_APIKEY",
     "RUNPOD_API_KEY_NEW", "GITHUB_PAT", "AWS_ACCESS_KEY_ID", "DB_PASSWORD", "api-key"],
)  # fmt: skip
def test_credential_names(name):
    assert is_credential_name(name)
    assert engine_environment({name: "x"}) == {}


@pytest.mark.parametrize(
    "name",
    ["CUDA_VISIBLE_DEVICES", "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA", "NCCL_IB_PKEY",
     "UCX_NET_DEVICES", "GLOO_SOCKET_IFNAME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
     "HF_TOKEN_PATH", "VLLM_NUM_TOKEN_BLOCKS", "TOKENIZERS_PARALLELISM", "PATH"],
)  # fmt: skip
def test_what_an_engine_needs_is_kept(name):
    assert engine_environment({name: "x"}) == {name: "x"}


def test_readable_credentials_names_them_without_values(tmp_path):
    for pid, environ in ((1, b"PATH=/bin\0RUNPOD_API_KEY=abc\0"), (2, b"HF_TOKEN=\0"), (3, b"")):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "environ").write_bytes(environ)
    assert readable_credentials(tmp_path) == ["RUNPOD_API_KEY"]
