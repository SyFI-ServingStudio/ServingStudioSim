"""Profile vLLM's NVFP4 input staging for a fused MoE launch."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from profiling.runners.attention.mla_token_ops_vllm import bf16_rows, measure
from profiling.runners.exceptions import KernelLaunchFailed, ProfilerNotImplemented
from profiling.runners.metrics import ComputeMetrics

_NAME = "moe_nvfp4_input_staging:vllm_triton"
_SHARED = ("none", "mxfp8_e4m3")
# Rows of one shared-expert GEMM tile, which lays out its scales.
_SHARED_BLOCK_M = 128


def logical_bytes(
    num_tokens: int, hidden_size: int, top_k: int, num_local_experts: int, shared_dtype: str
) -> int:
    row = 2 * hidden_size + hidden_size // 2 + hidden_size // 16 + 4 + 16 * top_k
    if shared_dtype != "none":
        row += hidden_size + hidden_size // 32
    return num_tokens * row + 8 * num_local_experts


def profile_moe_nvfp4_input_staging(
    num_tokens: int, hidden_size: int, top_k: int, num_local_experts: int, shared_dtype: str
) -> ComputeMetrics:
    if min(num_tokens, hidden_size, top_k, num_local_experts) < 1 or hidden_size % 128:
        raise ProfilerNotImplemented(f"{_NAME} needs positive sizes and hidden_size % 128 == 0")
    if shared_dtype not in _SHARED:
        raise ProfilerNotImplemented(f"{_NAME} takes shared_dtype in {_SHARED}")

    def build(torch: Any) -> Callable[[], Any]:
        from vllm.model_executor.layers.fused_moe.prepare_megamoe import (
            prepare_megamoe_nvfp4_inputs,
        )

        def empty(*shape: int, dtype: Any) -> Any:
            return torch.empty(shape, dtype=dtype, device="cuda")

        hidden = bf16_rows(torch, 0, num_tokens, hidden_size)
        ids = torch.randint(0, 8 * num_local_experts, (num_tokens, top_k), device="cuda")
        ids = ids.to(torch.int32)
        weights = torch.rand((num_tokens, top_k), device="cuda")
        x = empty(num_tokens, hidden_size // 2, dtype=torch.uint8)
        x_sf = empty(num_tokens, hidden_size // 64, dtype=torch.int32)
        x_scales = empty(num_tokens, dtype=torch.float32)
        out_ids, out_weights = torch.empty_like(ids), torch.empty_like(weights)
        shared = {}
        if shared_dtype != "none":
            tiles = -(-num_tokens // _SHARED_BLOCK_M)
            # DeepGEMM's shared-input scales: [128-value group, row], packed words.
            scale = empty(hidden_size // 128, tiles * _SHARED_BLOCK_M, dtype=torch.int32)
            shared = {
                "shared_x": empty(num_tokens, hidden_size, dtype=torch.float8_e4m3fn),
                "shared_x_sf": scale.t(),
                "shared_block_m": _SHARED_BLOCK_M,
            }
        w2 = torch.ones(num_local_experts, device="cuda")
        alpha = torch.empty_like(w2)

        def launch() -> None:
            prepare_megamoe_nvfp4_inputs(
                hidden,
                weights,
                ids,
                x,
                x_sf,
                x_scales,
                out_ids,
                out_weights,
                w2_global_scale=w2,
                l2_alpha=alpha,
                **shared,
            )

        launch()
        torch.testing.assert_close(
            x_scales, hidden.float().abs().amax(dim=-1) / 2688, atol=0.0, rtol=1e-5
        )
        if not torch.equal(out_ids, ids) or not torch.equal(alpha, w2):
            raise KernelLaunchFailed(f"{_NAME} staged other ids or scales")
        return launch

    num_bytes = logical_bytes(num_tokens, hidden_size, top_k, num_local_experts, shared_dtype)
    return measure(_NAME, build, num_bytes)
