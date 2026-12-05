"""Install additional bit-exact preflight checks in a scratch profiler checkout."""
from pathlib import Path


def check_exact(torch, dist, rank, x, w, launch, operation):
    """Each row selects one weight column, so every BF16 partial and sum is exact."""
    from types import SimpleNamespace

    exact_x = torch.zeros_like(x)
    generator = torch.Generator(device=x.device).manual_seed(101 + rank)
    cols = torch.randint(x.shape[1], (x.shape[0], 1), device=x.device, generator=generator)
    exact_x.scatter_(1, cols, 1)
    exact_w = torch.randint(-9, 10, w.shape, device=w.device, generator=generator).bfloat16()
    if operation == 'ag':
        got = launch(x=exact_x, w=exact_w)
        parts = [torch.empty_like(exact_x) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, exact_x)
        expected = torch.cat(parts).float() @ exact_w.float().T
    else:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        linear = SimpleNamespace(weight=exact_w, quant_method=UnquantizedLinearMethod(), weight_scale=None)
        got = launch(x=exact_x, linear=linear)
        partial = exact_x.float() @ exact_w.float().T
        dist.all_reduce(partial)
        expected = partial.chunk(dist.get_world_size())[rank]
    ok = torch.tensor(int(torch.equal(got.float(), expected)), device=x.device)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise ValueError(f'{operation}: incorrect fused output on exactly representable integers')


def install():
    import inspect
    for kind, operation in [('fused_ag_gemm', 'ag'), ('cute_gemm_rs', 'rs')]:
        path = Path(f'profiling/runners/comm/{kind}.py')
        source = path.read_text()
        marker = '# Correctness check against FP32 PyTorch'
        line = next(line for line in source.splitlines() if marker in line)
        indent = line[:line.index('#')]
        source = source.replace(line, f"{indent}check_exact(torch, dist, rank, x, w, launch, '{operation}')\n{line}")
        source = source.replace('CuptiKernelProfiler(device=device', 'CuptiKernelProfiler(device=device, clear_l2_bytes=256 << 20')
        path.write_text(source + '\n' + inspect.getsource(check_exact))


if __name__ == '__main__':
    install()
