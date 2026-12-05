"""IKET-trace the real FlashInfer 2-CTA 192+64 kernel, without changing the installation.

Run inside CUTLASS DSL 4.9 with run-iket, against FlashInfer 0.6.11.post3.
Scopes bracket original role calls in temporary, importable source copies. Only
one launch is instrumented, and its output is checked; trace durations are not
used for the profiler database. --extra-site adds FlashInfer dependencies *after*
the active IKET environment, so it does not shadow the instrumented CUTLASS DSL.
"""

import argparse
import ast
import importlib
import importlib.util
import sys
import tempfile
from pathlib import Path

import cutlass.cute as cute
import torch


class Instrument(ast.NodeTransformer):
    def __init__(self):
        self.role = None
        self.active = False

    def visit_ClassDef(self, node):
        self.role = {
            "MLAFP8LoaderKRole": "K",
            "MLAFP8LoaderVRole": "V",
            "MLAMmaFP8Role": "MMA",
            "MLAComputeRole": "softmax",
            "MLACorrectionRole": "O",
            "Paged192Attention": "merge",
        }.get(node.name)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        self.active = node.name == "run" and self.role is not None
        if node.name == "reduction_kernel" and self.role == "merge":
            # The CuTe merge has two static loops followed by the bounded tail.
            work = next(
                stmt
                for stmt in node.body
                if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "length > 0"
            )
            loops = [i for i, stmt in enumerate(work.body) if isinstance(stmt, ast.For)]
            a, b = loops
            work.body = (
                work.body[:a]
                + self.bracket([work.body[a]], "merge.max")
                + work.body[a + 1 : b]
                + self.bracket([work.body[b]], "merge.weighted_sum")
                + self.bracket(work.body[b + 1 :], "merge.output")
            )
            return node
        if node.name == "map_pages":
            loops = [i for i, v in enumerate(node.body) if isinstance(v, ast.For)]
            for ix, label in zip(loops, ("page_map.gather", "page_map.compact")):
                node.body[ix].body = self.bracket(node.body[ix].body, label)
            node.body[loops[-1] + 1 :] = self.bracket(node.body[loops[-1] + 1 :], "page_map.tail")
            return node
        return self.generic_visit(node)

    @staticmethod
    def bracket(body, label):
        return [
            ast.parse(f"iket.range_push({label!r})").body[0],
            *body,
            ast.parse("iket.range_pop()").body[0],
        ]

    def event(self, node):
        if not self.active or not isinstance(node.value, ast.Call):
            return node
        call = ast.unparse(node.value.func)
        name = call.split(".")[-1]
        if name in ("wait_and_advance", "acquire_and_advance"):
            edge = call.split(".")[0].removesuffix("_producer").removesuffix("_consumer")
            label = f"{self.role}.wait.{edge}"
        elif name in ("_load_q_tma", "_load_k_one_tile", "_load_v_one_tile"):
            label = f"{self.role}.load"
        elif name.startswith("_gemm_qk"):
            label = "MMA.issue.QK"
        elif name.startswith("_gemm_pv"):
            label = "MMA.issue.PV"
        elif name == "softmax":
            label = "softmax.compute"
        elif "epilogue" in name:
            label = "O.epilogue"
        elif "rescale" in name or "correct" in name:
            label = "O.correction"
        else:
            return node
        return [
            ast.parse(f"iket.range_push({label!r})").body[0],
            node,
            ast.parse("iket.range_pop()").body[0],
        ]

    visit_Assign = event
    visit_Expr = event


def load_traced(tmp):
    base = "flashinfer.cute_dsl.attention."
    names = [
        "roles.mla_loader_fp8",
        "roles.mla_mma_fp8",
        "roles.mla_compute",
        "roles.mla_correction",
        "mla_decode_fp8",
    ]
    all_names = [base + part for part in names] + [
        "profiling.runners.attention.sparse_shared_kv_cute_pages",
        "profiling.runners.attention.sparse_shared_kv_cute_decode",
    ]
    for name in all_names:
        part = name
        orig = Path(importlib.import_module(name).__file__)
        src = orig.read_text()
        tree = Instrument().visit(ast.parse(src))
        path = tmp / (part.split(".")[-1] + ".py")
        path.write_text("from cutlass.cute.experimental import iket\n" + ast.unparse(tree))
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extra-site")
    p.add_argument("--rows", type=int, default=72)
    p.add_argument("--context", type=int, default=32768)
    args = p.parse_args()
    if args.extra_site:
        sys.path.append(args.extra_site)
    # FlashInfer 0.6.11 references the old location in annotations under 4.9.
    for attr in ("ThrMma", "TiledMma", "ThrCopy", "TiledCopy"):
        if not hasattr(cute.core, attr):
            setattr(cute.core, attr, getattr(cute, attr))
    with tempfile.TemporaryDirectory() as root:
        load_traced(Path(root))
        from batched import physical_inputs

        from profiling.profilers.cupti_kernel_profiler import clear_l2_cache
        from profiling.runners.attention.sparse_shared_kv_cute_decode import make_launch
        from profiling.runners.attention.sparse_shared_kv_inputs import check_output, reference

        x = physical_inputs(args.rows, args.context, 128, 9)
        ex = reference(x, 16, 0)
        fn = make_launch(x, 16)
        clear_l2_cache(torch.ones(256 * 2**20 // 4, device=x[0].device, dtype=torch.float32))
        fn()
        torch.cuda.synchronize()
        check_output(x[-1][0], ex)
        print("IKET CuTe output OK", flush=True)


if __name__ == "__main__":
    main()
