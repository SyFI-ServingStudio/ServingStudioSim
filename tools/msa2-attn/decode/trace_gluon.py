"""Trace warp roles from a temporary instrumented copy; never time or ship its kernel.

Proton's instrumentation backend emits a Perfetto-readable JSON trace. Use one
small launch; it records every warp. The copy imports the unmodified geometry
and input helpers; it changes only bracketed calls to Proton, not dataflow.
"""

import argparse
import ast
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import torch
import triton.profiler as proton
from triton.profiler import mode

from profiling.runners.attention import sparse_shared_kv_decode as umma
from profiling.runners.attention import sparse_shared_kv_decode_warp as warp
from profiling.runners.attention import sparse_shared_kv_decode_ws as ws
from profiling.runners.attention.sparse_shared_kv_inputs import check_output, make_inputs, reference


class Instrument(ast.NodeTransformer):
    """Expose each role and each actual wait or issue within the role."""

    def visit_FunctionDef(self, node):
        self.role = {
            "_producer": "fetch",
            "_issue": "issue",
            "_pv": "pv",
            "_soft": "softmax",
            "_warp": "warp",
            "_decode": "umma",
        }.get(node.name)
        if self.role is None:
            return node
        self.generic_visit(node)
        node.body = self.bracket(node.body, self.role)
        return node

    def visit_Expr(self, node):
        if not isinstance(node.value, ast.Call):
            return node
        name = ast.unparse(node.value.func)
        if self.role and (
            name.startswith(("mbarrier.wait", "tcgen05_mma", "tma.async_"))
            or name == "ps.index(side).store"
        ):
            return self.bracket([node], self.role + "." + name.split(".")[-1])
        return node

    def visit_Assign(self, node):
        if self.role in ("warp", "umma") and isinstance(node.value, ast.Call):
            call = ast.unparse(node.value.func)
            if call in ("mma_v2", "gl.exp2", "_load"):
                return self.bracket([node], self.role + "." + ast.unparse(node.targets[0]))
        return node

    @staticmethod
    def bracket(body, name):
        return [
            ast.parse(f"pl.enter_scope({name!r})").body[0],
            *body,
            ast.parse(f"pl.exit_scope({name!r})").body[0],
        ]


def trace(output, role):
    source, nr, heads = {"ws": (ws, 72, 128), "warp": (warp, 1, 16), "umma": (umma, 9, 16)}[role]
    args = make_inputs(nr, 32768, heads, 256, 192, 16, 128, min(nr, 9))
    expected = reference(args, 16, 0)
    module = source.__name__
    src = Path(source.__file__).read_text()
    tree = Instrument().visit(ast.parse(src))
    with tempfile.TemporaryDirectory() as root:
        file = Path(root) / "instrumented.py"
        file.write_text("import triton.profiler.language as pl\n" + ast.unparse(tree))
        spec = importlib.util.spec_from_file_location(module, file)
        instrumented = importlib.util.module_from_spec(spec)
        sys.modules[module] = instrumented
        spec.loader.exec_module(instrumented)
        if role == "ws":
            launch = umma.make_umma(args, 16, bn=128, bh=64, splits=1, bulk=True, ws=2)
        elif role == "umma":
            launch = instrumented.make_launch(args, 16)
        else:
            launch = instrumented.make_launch(args, 16, bn=64, bh=16)
        finished = False
        if role != "ws":
            merge = instrumented._merge

            class FinishBeforeMerge:
                def __getitem__(self, grid):
                    def call(*args, **kwargs):
                        nonlocal finished
                        torch.cuda.synchronize()
                        proton.finalize()
                        finished = True
                        return merge[grid](*args, **kwargs)

                    return call

            instrumented._merge = FinishBeforeMerge()
        proton.start(
            str(output),
            backend="instrumentation",
            data="trace",
            mode=mode.Default(
                granularity="warp",
                buffer_type="global",
                buffer_size=65536 if role == "ws" else 2048,
            ),
        )
        launch()
        torch.cuda.synchronize()
        if not finished:
            proton.finalize()
        check_output(args[-1][0], expected)
        path = Path(str(output) + ".chrome_trace")
        data = json.loads(path.read_text())
        # Keep every event of CTA0 without committing a many-MB all-CTA trace.
        data["traceEvents"] = [
            e for e in data["traceEvents"] if str(e.get("pid", "")).endswith(" CTA0")
        ]
        if not data["traceEvents"]:
            raise RuntimeError("CTA0 missing from trace")
        path.with_suffix(".cta0.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--role", choices=["ws", "warp", "umma"], default="ws")
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trace(args.output, args.role)
