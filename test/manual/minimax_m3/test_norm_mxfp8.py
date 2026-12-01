"""The MoE finalize + all-reduce + residual add + norm kernel with the MXFP8
epilogue (``SGLANG_MINIMAX_M3_NORM_MXFP8``) against the stock chain.

On every rank and at each launch geometry the op must return the same BF16 norm
and residual as ``moe_finalize_all_reduce_residual_norm``, bit for bit, and its
E4M3 values and UE8M0 scales must equal ``mxfp8_quantize`` of that norm, the
128-row scale padding included. A last check feeds both forms to the MXFP8
GEMM and compares the outputs bitwise.

    python3 test/manual/minimax_m3/test_norm_mxfp8.py --num-gpu 2

relaunches under torchrun (2, 4 or 8 GPUs; MiniMax-M3.1 top-k is 4).
"""

from __future__ import annotations

import atexit
import logging
import os

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication import all_reduce_fusion
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.kernels.utils import multigpu_pytest_main

H = 6144
TOP_K = 4
EPS = 1e-6
# 1shot and 2shot at either world size (2shot from 8 rows at 8 ranks, 48 at 4),
# a second scale row group (row 32+) and the 128-row ceiling.
ROWS = [1, 7, 8, 16, 33, 47, 48, 128]


@cache_once
def _init():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    comm = CustomAllReduceV2(
        coord.cpu_group,
        torch.device(f"cuda:{local_rank}"),
        max_pull_size=0,
        max_pull_blocks=0,
        max_push_size=4 * 1024 * 1024,
        max_push_blocks=512,
    )
    assert not comm.disabled
    all_reduce_fusion.register_comm(lambda: comm.obj, world_size=comm.world_size)
    register_comm_cleanup(comm)
    return coord


def _inputs(rows: int, shared: bool):
    coord = _init()
    g = torch.Generator(device="cuda").manual_seed(rows)  # same on every rank
    residual = torch.randn(rows, H, device="cuda", generator=g).bfloat16()
    gamma = (1 + 0.1 * torch.randn(H, device="cuda", generator=g)).bfloat16()
    permuted = rows * TOP_K + 64
    # Rank-dependent partials; an all-zero row and a tiny row exercise the
    # zero and subnormal scale conversions.
    scale = (coord.rank + 1) / 4
    gemm2 = torch.randn(permuted, H, device="cuda").bfloat16() * scale
    idx = torch.randperm(permuted, device="cuda")[: rows * TOP_K].int()
    idx[:: 2 * TOP_K + 1] = -1  # dropped slots contribute nothing
    weights = torch.rand(rows, TOP_K, device="cuda")
    sh = torch.randn(rows, H, device="cuda").bfloat16() * scale if shared else None
    return residual, gamma, gemm2, idx, weights, sh


def _run_pair(rows: int, shared: bool):
    coord = _init()
    residual, gamma, gemm2, idx, weights, sh = _inputs(rows, shared)
    kw = dict(world_size=coord.world_size, hidden_dim=H)
    ref_norm, ref_res = all_reduce_fusion.moe_finalize_all_reduce_residual_norm(
        gemm2,
        idx,
        weights,
        TOP_K,
        sh,
        residual,
        gamma,
        EPS,
        residual_out=torch.empty_like(residual),
        **kw,
    )
    # Twice: the second call runs on the plane's other phase.
    for _ in range(2):
        out = all_reduce_fusion.moe_finalize_all_reduce_residual_norm_mxfp8(
            gemm2,
            idx,
            weights,
            TOP_K,
            sh,
            residual,
            gamma,
            EPS,
            residual_out=torch.empty_like(residual),
            **kw,
        )
        all_reduce_fusion.moe_finalize_all_reduce_residual_norm(
            gemm2,
            idx,
            weights,
            TOP_K,
            sh,
            residual,
            gamma,
            EPS,
            residual_out=torch.empty_like(residual),
            **kw,
        )
    torch.cuda.synchronize()
    return ref_norm, ref_res, out


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("rows", ROWS)
def test_norm_mxfp8_matches_stock(rows: int, shared: bool):
    # The quantize the MXFP8 linear launches on a BF16 input.
    from sglang.srt.layers.quantization.fp8_utils import (
        flashinfer_mxfp8_quantize as mxfp8_quantize,
    )

    ref_norm, ref_res, (normed, residual_out, data, scales) = _run_pair(rows, shared)
    assert torch.equal(normed, ref_norm), "BF16 norm differs from the stock kernel"
    assert torch.equal(residual_out, ref_res), "residual differs from the stock kernel"
    ref_q, ref_sf = mxfp8_quantize(ref_norm, is_sf_swizzled_layout=True, alignment=32)
    assert torch.equal(data.view(torch.uint8), ref_q.view(torch.uint8)), (
        "E4M3 values differ from mxfp8_quantize"
    )
    ref_sf = ref_sf.view(torch.uint8).reshape(-1)
    assert scales.numel() == ref_sf.numel(), (scales.numel(), ref_sf.numel())
    assert torch.equal(scales, ref_sf), "UE8M0 scales differ from mxfp8_quantize"


@pytest.mark.parametrize("rows", [8, 16])
def test_gemm_reads_the_same_input(rows: int):
    """The QKV-sized MXFP8 GEMM on the epilogue's pair equals the GEMM that
    quantizes the BF16 norm itself."""
    from flashinfer import block_scale_interleave

    from sglang.srt.layers.quantization.fp8_utils import (
        flashinfer_mxfp8_blockscaled_linear,
    )

    ref_norm, _, (_, _, data, scales) = _run_pair(rows, True)
    n = 12 * 128  # a TP8 rank's Q, K, V, index-Q and index-K heads
    g = torch.Generator(device="cuda").manual_seed(7)
    w = (torch.randn(n, H, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    w_sf = torch.randint(
        121, 124, (n, H // 32), dtype=torch.uint8, device="cuda", generator=g
    )
    w_sf = block_scale_interleave(w_sf).contiguous().view(torch.uint8).reshape(-1)
    kw = dict(weight=w, weight_scale=w_sf, backend="cute-dsl", pin_tactic=True)
    stock = flashinfer_mxfp8_blockscaled_linear(ref_norm, **kw)
    fused = flashinfer_mxfp8_blockscaled_linear(data, input_scale=scales, **kw)
    torch.cuda.synchronize()
    assert fused.dtype == stock.dtype == torch.bfloat16
    assert torch.equal(fused, stock)


@pytest.mark.parametrize("rows", [1, 8, 16, 32])
def test_early_release_keeps_the_bits(rows: int):
    """``early_release`` (SGLANG_MINIMAX_M3_FINALIZE_EARLY_RELEASE) launches the
    kernel's dependents before its norm and quantization are written. The
    dependent in the server is the QKV GEMM, launched right behind: its output
    and the kernel's four outputs are the same bits as without it."""
    from flashinfer import block_scale_interleave

    from sglang.srt.layers.quantization.fp8_utils import (
        flashinfer_mxfp8_blockscaled_linear,
    )

    coord = _init()
    residual, gamma, gemm2, idx, weights, sh = _inputs(rows, True)
    n = 12 * 128
    g = torch.Generator(device="cuda").manual_seed(11)
    w = (torch.randn(n, H, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    w_sf = torch.randint(
        121, 124, (n, H // 32), dtype=torch.uint8, device="cuda", generator=g
    )
    w_sf = block_scale_interleave(w_sf).contiguous().view(torch.uint8).reshape(-1)

    def chain(early_release: bool):
        out = all_reduce_fusion.moe_finalize_all_reduce_residual_norm_mxfp8(
            gemm2,
            idx,
            weights,
            TOP_K,
            sh,
            residual,
            gamma,
            EPS,
            residual_out=torch.empty_like(residual),
            world_size=coord.world_size,
            hidden_dim=H,
            early_release=early_release,
        )
        qkv = flashinfer_mxfp8_blockscaled_linear(
            out[2],
            input_scale=out[3],
            weight=w,
            weight_scale=w_sf,
            backend="cute-dsl",
            pin_tactic=True,
        )
        return (*out, qkv)

    ref = chain(False)
    torch.cuda.synchronize()
    names = ("normed", "residual_out", "quantized", "scales", "QKV GEMM output")
    for _ in range(50):
        got = chain(True)
        torch.cuda.synchronize()
        for name, a, b in zip(names, got, ref):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
                f"{name} changed with early_release"
            )


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2,))
