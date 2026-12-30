"""SGLang's call of the ReLU² mega MoE, which leaves every rank's output rows on every rank.

Kind ``mega_moe_relu2_postnorm``, backend ``deepgemm_gathered_output``.

``sglang/srt/layers/moe/ergo_mega_moe.py`` runs it where attention TP keeps every token on every
rank: each rank routes its own slice of the tokens, and the kernel writes the outputs to all ranks
(``broadcast_y``) instead of an all-gather after it. It differs from ``mega_moe_relu2_postnorm.py``:

- the output is a leading slice of the symmetric buffer that every rank's kernel writes to;
- the shared expert is not in the launch, so ``num_shared_experts`` is 0;
- the buffer always has SGLang's capacity, because it sets the kernel's M block size, and a
  larger slice of tokens runs as several launches;
- the kernel leaves some SMs free, as many as SGLang configures.

Weights, routing, the Torch reference and the timer are the other runner's.
"""

from __future__ import annotations

from typing import Any

from profiling.runners.comm._batch import all_error
from profiling.runners.exceptions import ProfilerNotImplemented
from profiling.runners.metrics import RunnerResult
from profiling.runners.moe import mega_moe_relu2_postnorm as base


def profile_mega_moe_relu2_postnorm_gathered_batch(kwargs_list: list[dict]) -> list[RunnerResult]:
    if not kwargs_list:
        return []
    try:
        from sglang.srt.environ import envs

        # The engine's own launch limit, 1,920 tokens per rank unless its variable is set.
        capacity = envs.SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    except (ImportError, AttributeError) as exc:
        return all_error(len(kwargs_list), f"SGLang's ReLU² mega MoE is required: {exc}")
    for spec in kwargs_list:
        if int(spec["num_shared_experts"]):
            return all_error(len(kwargs_list), "the shared expert is not in this launch")
        if int(spec["num_tokens"]) > capacity:
            return all_error(len(kwargs_list), f"a launch takes at most {capacity} tokens per rank")
    return base.run_batch(kwargs_list, [capacity] * len(kwargs_list), _GatheredLayer)


class _GatheredLayer(base._Layer):
    def allocate(self, capacity: int) -> None:
        import torch.distributed as dist

        try:
            from deep_gemm.mega import SymmBuffer
            from sglang.srt.layers.moe.mega_moe import _destroy_mega_moe_localizer
        except ImportError as exc:
            raise ProfilerNotImplemented("SGLang and its DeepGEMM build are required") from exc

        self._free_buffer()
        with _sglang_sm_count(self.dg):
            self.buffer = SymmBuffer(
                dist.group.WORLD,
                self.num_experts,
                capacity,
                self.top_k,
                self.hidden,
                self.intermediate,
                mma_type=base.MMA_TYPE,
                activation=base.ACTIVATION,
                gather_output=True,
            )
        _destroy_mega_moe_localizer()

    def _output(self, num_tokens: int) -> Any:
        return self.buffer.gathered_y[: self.world_size * num_tokens]

    def _output_rows(self, num_tokens: int) -> slice:
        return slice(None)

    def _call(self, y: Any, x_bf16: Any) -> None:
        with _sglang_sm_count(self.dg):
            self.dg.fp8_fp4_mega_moe(
                y,
                self.l1,
                self.l2,
                self.buffer,
                recipe=(1, 1, 32),
                activation=base.ACTIVATION,
                fast_math=True,
                post_expert_norm=True,
                post_expert_norm_weight=self.post_expert_norm_scales,
                post_expert_norm_eps=base.POST_EXPERT_NORM_EPS,
                broadcast_y=True,
            )


def _sglang_sm_count(dg: Any) -> Any:
    """The SM count SGLang sets around each use of the kernel: two fewer than the GPU has."""
    from sglang.srt.layers.moe.mega_moe import _configure_mega_moe_deep_gemm_num_sms

    return _configure_mega_moe_deep_gemm_num_sms(dg)
