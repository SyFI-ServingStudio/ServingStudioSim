"""TMEM register layouts moved from a helper in Triton 3.6 to descriptor types in 3.8."""

try:
    from triton.experimental.gluon.language.nvidia.blackwell import get_tmem_reg_layout
except ImportError:
    from triton.experimental import gluon
    from triton.experimental.gluon.language.nvidia.blackwell import tensor_memory_descriptor_type

    @gluon.constexpr_function
    def get_tmem_reg_layout(dtype, shape, layout, num_warps, instr_variant="32x32b"):
        return tensor_memory_descriptor_type(dtype, shape, layout, shape).get_reg_layout(
            num_warps=num_warps, instr_variant=instr_variant
        )
