"""Cold causal ladder using the actual FlashInfer SM10x warp schedules and TMA pipeline.

Compile each rung in a separate process. Kept: paged data, tiles, persistent
cluster grid, slots, barriers and actual transfer completions. Removed per rung:
A removes QK/PV/softmax/epilogue; B admits QK; C admits online softmax+P/metadata;
D admits PV and max rescaling; E admits epilogue including split writes. Full
additionally counts the real separate split merge. The map runs before every
call. Stage-specific CUPTI filters measure the same logical launch, not a warm
microbenchmark. Only E/full return meaningful attention values.
"""

import argparse
import ast
import importlib
import importlib.util
import sys
import tempfile
from pathlib import Path

import torch
import triton

from batched import force_displacement, physical_inputs
from profiling.profilers.timer import Timer
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, reference


@triton.jit
def _empty():
    return


class Ablate(ast.NodeTransformer):
    def __init__(self, rung):
        self.rung = rung

    def visit_FunctionDef(self, node):
        name = node.name
        r = self.rung if self.rung not in ("Z", "K") else "A"
        if (self.rung == "Z" and name == "_load_k_one_tile") or (
            self.rung in ("Z", "K") and name == "_load_v_one_tile"
        ):
            node.body = [ast.Pass()]
        if (r < "B" and name.startswith("_gemm_qk_")) or (r < "D" and name.startswith("_gemm_pv_")):
            node.body = [ast.Pass()]
        if r < "C" and name == "softmax":
            node.body = ast.parse("""
p_mma_handle.commit()
p_cor_handle.commit()
mma_s_handle.release()
return self.acc_dtype(0), self.acc_dtype(1), self.acc_dtype(1)
""").body
        if r < "C" and name == "get_correction_factor":
            node.body = ast.parse("""
p_cor_handle.release()
return self.acc_dtype(1),self.acc_dtype(0),self.acc_dtype(1),cutlass.Int32(1)
""").body
        if r < "D" and name == "_rescale_one_iter":
            node.body = [ast.Pass()]
        if r < "E" and name == "_epilogue_one_iter":
            node.body = [ast.Pass()]
        return node


def replace_roles(tmp, rung):
    root = "flashinfer.cute_dsl.attention."
    vendor = importlib.import_module(root + "mla_decode_fp8")
    mods = [
        ("mla_loader_fp8", "MLAFP8LoaderKRole"),
        ("mla_mma_fp8", "MLAMmaFP8Role"),
        ("mla_compute", "MLAComputeRole"),
        ("mla_correction", "MLACorrectionRole"),
    ]
    for part, cl in mods:
        name = root + "roles." + part
        old = importlib.import_module(name)
        src = Path(old.__file__).read_text()
        tree = Ablate(rung).visit(ast.parse(src))
        newpath = tmp / (part + ".py")
        newpath.write_text(ast.unparse(tree))
        spec = importlib.util.spec_from_file_location(name, newpath)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        setattr(vendor, cl, getattr(mod, cl))

        if part == "mla_loader_fp8":
            setattr(vendor, "MLAFP8LoaderVRole", mod.MLAFP8LoaderVRole)
    if rung in ("Z", "K"):
        name = vendor.__name__
        src = Path(vendor.__file__).read_text()
        for key in ("vc", "kc") if rung == "Z" else ("vc",):
            old = f"self.tma_copy_{key}_bytes = lp.tma_copy_{key}_bytes"
            assert old in src
            src = src.replace(old, f"self.tma_copy_{key}_bytes = 0")
        path = tmp / "mla_decode_fp8.py"
        path.write_text(src)
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)


def us(fn, filter=None):
    return 1000 * Timer.cupti(
        fn, warmup=3, min_duration_ms=6, min_rep=15, max_rep=100, kernel_name=filter
    )


def run(rung, shapes, profile):
    from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch

    for shape in shapes:
        b, c, g = map(int, shape.split(":"))
        h = 128
        r = b * g
        x = physical_inputs(r, c, h, g)
        fn = make_launch(x, 16)
        ix = sorted({0, r // 2, r - 1})
        ex = torch.stack([reference(x, 16, i) for i in ix])
        # No invalid addresses are ever supplied to the last-stage reducer even
        # in an ablation. Its inputs in A..D are initialized, not random NaNs.
        import inspect

        ws = inspect.getclosurevars(fn).nonlocals.get("ws")
        if ws is not None:
            ws.zero_()
        fn()
        torch.cuda.synchronize()
        if rung == "E":
            check_output(x[-1][ix], ex)
        if profile:
            from profiling.profilers.cupti_kernel_profiler import clear_l2_cache

            clear_l2_cache(torch.ones(256 * 2**20 // 4, device="cuda", dtype=torch.float32))
            torch.cuda.cudart().cudaProfilerStart()
            fn()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        else:
            empty = us(lambda: _empty[(1,)]())
            map_t = us(fn, "map_pages")
            main = us(fn, "split_kv_kernel")
            merge = us(fn, "reduction_kernel") if ws is not None and rung == "E" else 0.0
            total = us(fn) if rung == "E" else float("nan")
            print(
                f"LADDER,{rung},{b},{c},{g},{empty:.3f},{map_t:.3f},{main:.3f},{merge:.3f},{total:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rung", choices=list("ZKABCDE"))
    p.add_argument("--shape", nargs="+", default=["4:131072:9", "128:131072:9"])
    p.add_argument("--profile", action="store_true")
    opt = p.parse_args()
    force_displacement()
    with tempfile.TemporaryDirectory() as tmp:
        if opt.rung != "E":
            replace_roles(Path(tmp), opt.rung)
        run(opt.rung, opt.shape, opt.profile)
