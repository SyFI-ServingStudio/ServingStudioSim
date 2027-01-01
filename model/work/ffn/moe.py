"""Mixture-of-experts FFN: a router + top_k routed experts (+ optional shared expert).

Each token flows through ``top_k`` of ``num_experts`` routed experts (``activated_mult
= top_k``, ``total_count = num_experts``). The routed groups are ``routed=True``: which
experts a step reads is a run fact, so their weight bytes come from the simulator's
routed MoE leaves, not from here (``Segment.routed``). An always-on shared expert
(Qwen2-MoE / DeepSeek style; ``shared_intermediate > 0``) adds two dense groups every
token. With ``routed_hidden`` the routed experts read and write a narrower latent: one
down and one up projection run around them for every token (Hy4.1-flash).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core import MatmulGroup


@dataclass
class MoE:
    hidden: int
    moe_intermediate: int
    num_experts: int
    top_k: int
    shared_intermediate: int = 0  # 0 = no shared expert
    # Checkpoint name of the shared-expert submodule. DeepSeek/GLM use the plural
    # `shared_experts`; Qwen2-MoE uses `shared_expert`. Only matters for matching a
    # quantized config's modules_to_not_convert.
    shared_module: str = "shared_experts"
    shared_gate: bool = False
    # Prepended to every module path this FFN reports. A quantization config's
    # inclusion/exclusion lists are matched layer-relative, so two layers whose
    # submodules have the same names cannot be told apart by path alone. Naming a
    # stack that is quantized differently from the body (GLM-5.2's MTP layer
    # keeps BF16 experts under an NVFP4 checkpoint) is what makes them distinct.
    module_prefix: str = ""
    # Router logits beyond one per routed expert. Inkling's router also scores its
    # always-on sink experts (256 routed + 2 sink = 258 logits); the sink logits
    # weight the shared-expert outputs per token instead of selecting experts.
    router_extra_logits: int = 0
    # True = 3-matrix gated FFN (SwiGLU: gate_up = 2*I, down = I);
    # False = 2-matrix non-gated FFN (e.g. Ergo ReLU²: up = I, down = I).
    gated: bool = True
    # Width the routed experts read and write; 0 = ``hidden``, no latent projections.
    routed_hidden: int = 0

    def _module(self, path: str) -> str:
        return f"{self.module_prefix}.{path}" if self.module_prefix else path

    def matmul_groups(self) -> list[MatmulGroup]:
        if self.shared_gate and self.shared_intermediate <= 0:
            raise ValueError("shared_gate requires shared_intermediate > 0")
        up_mult = 2 if self.gated else 1
        routed_hidden = self.routed_hidden or self.hidden
        expert_up_name = "expert_gate_up" if self.gated else "expert_up"
        expert_up_mod = "mlp.experts.gate_up_proj" if self.gated else "mlp.experts.up_proj"
        groups = [
            # `mlp.gate` is the router matrix, and both GLM-5.2-FP8 and
            # Qwen3-235B-FP8 leave it at the master dtype.
            MatmulGroup(
                "router",
                n=self.num_experts + self.router_extra_logits,
                k=self.hidden,
                bucket="router",
                module=self._module("mlp.gate"),
            ),
            MatmulGroup(
                expert_up_name,
                n=up_mult * self.moe_intermediate,
                k=routed_hidden,
                activated_mult=self.top_k,
                total_count=self.num_experts,
                bucket="expert",
                routed=True,
                module=self._module(expert_up_mod),
            ),
            MatmulGroup(
                "expert_down",
                n=routed_hidden,
                k=self.moe_intermediate,
                activated_mult=self.top_k,
                total_count=self.num_experts,
                bucket="expert",
                routed=True,
                module=self._module("mlp.experts.down_proj"),
            ),
        ]
        if self.routed_hidden:
            groups.extend(
                MatmulGroup(
                    f"latent_{side}",
                    n=n,
                    k=k,
                    bucket="expert",
                    module=self._module(f"mlp.{module}"),
                )
                for side, n, k, module in (
                    ("down", self.routed_hidden, self.hidden, "routed_expert_down_proj"),
                    ("up", self.hidden, self.routed_hidden, "routed_expert_up_proj"),
                )
            )
        if self.shared_intermediate > 0:
            shared_up_name = "shared_gate_up" if self.gated else "shared_up"
            shared_up_mod = (
                f"mlp.{self.shared_module}.gate_up_proj"
                if self.gated
                else f"mlp.{self.shared_module}.up_proj"
            )
            groups.append(
                MatmulGroup(
                    shared_up_name,
                    n=up_mult * self.shared_intermediate,
                    k=self.hidden,
                    bucket="shared_expert",
                    module=self._module(shared_up_mod),
                )
            )
            groups.append(
                MatmulGroup(
                    "shared_down",
                    n=self.hidden,
                    k=self.shared_intermediate,
                    bucket="shared_expert",
                    module=self._module(f"mlp.{self.shared_module}.down_proj"),
                )
            )
            if self.shared_gate:
                groups.append(
                    MatmulGroup(
                        "shared_gate",
                        n=1,
                        k=self.hidden,
                        bucket="shared_expert",
                        module=self._module("mlp.shared_expert_gate"),
                    )
                )
        return groups
