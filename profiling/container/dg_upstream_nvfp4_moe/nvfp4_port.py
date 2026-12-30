"""NVFP4 W4A4 Mega MoE inference for upstream DeepGEMM 09e7d8e (on top of the M4 port, m4_port.py).

Adds, without changing any existing kernel or API at the shapes that ran before:
  - include/deep_gemm/impls/sm100_nvfp4_mega_moe_inference.cuh   (kernel, src/)
  - csrc/jit_kernels/impls/sm100_nvfp4_mega_moe_inference.hpp     (host launch, src/)
  - csrc/apis/mega_moe_inference.hpp: `get_symm_buffer_size_for_nvfp4_mega_moe_inference`,
    `nvfp4_mega_moe_inference` (src/nvfp4_api.hpp) and their registration
  - layout/mega_moe_inference.cuh: MegaMoEBuffer `nvfp4` flag (packed E2M1 tokens, per-16 E4M3 SF
    bytes, per-token FP32 input scale beside the ring's top-k weight). With `nvfp4 = false` the two
    extra buffers are empty and every offset is unchanged.

Usage: python3 nvfp4_port.py <DeepGEMM 09e7d8e checkout, already m4_port.py-patched>
"""
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent / "src"
inc = root / "deep_gemm/include/deep_gemm"


def sub(path, old, new, count=1):
    text = path.read_text()
    n = text.count(old)
    if n != count:
        raise SystemExit(f"{path.name}: expected {count} match(es), found {n}:\n{old}")
    path.write_text(text.replace(old, new))


# Layout: nvfp4 flag
lay = inc / "layout/mega_moe_inference.cuh"
sub(lay, """           l2_sf_buffer,
           combine_token_buffer;
""", """           l2_sf_buffer,
           combine_token_buffer;

    // NVFP4 only (empty otherwise): per-token FP32 input scale, input side and ring side
    Buffer input_x_scales_buffer,
           l1_x_scales_buffer;
    // NVFP4 with a fused MXFP8 shared expert (empty otherwise): the FP8 tokens the shared expert reads
    // (`shared_l1_token_buffer` points here instead of the packed E2M1 input tokens)
    Buffer shared_x_token_buffer;
""")
sub(lay, """                  const bool& with_sf,
                  const uint32_t& num_shared_experts = 0) {""",
    """                  const bool& with_sf,
                  const uint32_t& num_shared_experts = 0,
                  const bool& nvfp4 = false) {""")
sub(lay, """        const auto input_token_layout = layout::inference::Data(hidden * num_mma_elem_bytes);""",
    """        const auto input_token_layout = layout::inference::Data(nvfp4 ? hidden / 2 : hidden * num_mma_elem_bytes);""")
sub(lay, """        const auto intermediate_token_layout = layout::inference::Data(intermediate_hidden * num_mma_elem_bytes);""",
    """        const auto intermediate_token_layout = layout::inference::Data(nvfp4 ? intermediate_hidden / 2 : intermediate_hidden * num_mma_elem_bytes);""")
sub(lay, """        const auto input_sf_layout = layout::inference::Data(with_sf ? hidden / 32 : 0, false);
        const auto intermediate_sf_layout = layout::inference::Data(with_sf ? intermediate_hidden / 32 : 0, false);""",
    """        const auto input_sf_layout = layout::inference::Data(with_sf ? hidden / (nvfp4 ? 16 : 32) : 0, false);
        const auto intermediate_sf_layout = layout::inference::Data(with_sf ? intermediate_hidden / (nvfp4 ? 16 : 32) : 0, false);""")
sub(lay, """            with_sf ? l2_sf_buffer.get_end_ptr() : l2_token_buffer.get_end_ptr());
    }

    CUTLASS_HOST_DEVICE
    int64_t get_num_bytes() const {
        return static_cast<uint8_t*>(combine_token_buffer.get_end_ptr())""",
    """            with_sf ? l2_sf_buffer.get_end_ptr() : l2_token_buffer.get_end_ptr());

        const auto x_scale_layout = layout::inference::Data(sizeof(float), false);
        input_x_scales_buffer = Buffer(
            x_scale_layout, 1, nvfp4 ? num_max_tokens_per_rank : 0,
            combine_token_buffer.get_end_ptr());
        l1_x_scales_buffer = Buffer(
            x_scale_layout, 1, nvfp4 ? num_ring_tokens : 0,
            input_x_scales_buffer.get_end_ptr());
    }

    CUTLASS_HOST_DEVICE
    int64_t get_num_bytes() const {
        return static_cast<uint8_t*>(l1_x_scales_buffer.get_end_ptr())""")

# NVFP4 + fused MXFP8 shared expert: its own FP8 token copy and UE8M0-per-32 SF pages (sizes 0 without one,
# and every offset unchanged when `nvfp4 = false`)
sub(lay, """        // Shared expert buffers
        shared_l1_token_buffer = input_token_buffer;
        shared_l1_sf_buffer = Buffer(
            input_sf_layout, 1, num_shared_experts > 0 ? num_max_shared_sf_tokens : 0,
            input_topk_weights_buffer.get_end_ptr());""", """        // Shared expert buffers
        shared_x_token_buffer = Buffer(
            layout::inference::Data(hidden), 1, (nvfp4 and num_shared_experts > 0) ? num_max_tokens_per_rank : 0,
            input_topk_weights_buffer.get_end_ptr());
        shared_l1_token_buffer = nvfp4 ? shared_x_token_buffer : input_token_buffer;
        shared_l1_sf_buffer = Buffer(
            nvfp4 ? layout::inference::Data(with_sf ? hidden / 32 : 0, false) : input_sf_layout,
            1, num_shared_experts > 0 ? num_max_shared_sf_tokens : 0,
            shared_x_token_buffer.get_end_ptr());""")

# Kernel + host
shutil.copy(here / "sm100_nvfp4_mega_moe_inference.cuh", inc / "impls/sm100_nvfp4_mega_moe_inference.cuh")
shutil.copy(here / "sm100_nvfp4_mega_moe_inference.hpp",
            root / "csrc/jit_kernels/impls/sm100_nvfp4_mega_moe_inference.hpp")

# API
api = root / "csrc/apis/mega_moe_inference.hpp"
sub(api, '#include "../jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp"\n',
    '#include "../jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp"\n'
    '#include "../jit_kernels/impls/sm100_nvfp4_mega_moe_inference.hpp"\n')
sub(api, "static void register_apis(pybind11::module_& m) {\n",
    (here / "nvfp4_api.hpp").read_text() + "\nstatic void register_apis(pybind11::module_& m) {\n"
    '    m.def("get_symm_buffer_size_for_nvfp4_mega_moe_inference", &get_symm_buffer_size_for_nvfp4_mega_moe_inference);\n'
    '    m.def("nvfp4_mega_moe_inference", &nvfp4_mega_moe_inference);\n'
    '    m.def("get_nvfp4_mega_moe_trace", []() { return nvfp4_mega_moe_trace_buffer(); });\n')
print("nvfp4 port applied")
