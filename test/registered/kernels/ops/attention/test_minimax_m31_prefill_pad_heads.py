"""MSA-v1 NVFP4 prefill at 8 Q heads per KV head (a TP8 rank): the Q8KV4 kernel on
a zero-padded query against the dequantize + Q8K8 path it replaces."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.minimax_sparse_ops import msa_plan
from sglang.srt.layers.attention.minimax_sparse_ops.msa_plan import (
    MSA_V1_PREFILL_ATTENTION_AVAILABLE,
    MSA_V1_PREFILL_ATTENTION_Q4_AVAILABLE,
    MSAV1PrefillPlan,
)
from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import (
    MiniMaxM3Nvfp4IndexKPool,
    MiniMaxM3Nvfp4MainKVPool,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not (MSA_V1_PREFILL_ATTENTION_AVAILABLE and MSA_V1_PREFILL_ATTENTION_Q4_AVAILABLE),
    reason="needs the MiniMax MSA package (minimax-msa)",
)

PAGE = 128
# Well over the 16 pages top-k keeps, so scattered history pages are attended.
MAX_PAGES = 40
# (KV length, new tokens) per request: a cold prefill, a chunk over cached
# history ending mid-page, and a short request inside one page.
REQUESTS = ((33 * PAGE + 5, 33 * PAGE + 5), (MAX_PAGES * PAGE - 77, 300), (90, 90))


def _pools(kv_heads):
    torch.manual_seed(0)
    size = (len(REQUESTS) * MAX_PAGES + 1) * PAGE
    main = MiniMaxM3Nvfp4MainKVPool(
        size, PAGE, torch.float8_e4m3fn, kv_heads, 128, 1, "cuda", False
    )
    index = MiniMaxM3Nvfp4IndexKPool(
        size, PAGE, torch.float8_e4m3fn, 1, 128, 1, "cuda", False
    )
    slots = torch.arange(PAGE, size, device="cuda")
    k = torch.randn(slots.numel(), kv_heads, 128, device="cuda").bfloat16() * 0.3
    main.set_kv_buffer(SimpleNamespace(layer_id=0), slots, k, torch.randn_like(k))
    index.set_k_buffer(0, slots, k[:, :1].contiguous())
    return main, index


def _plan(kv_heads, *, qmul4):
    q_lens = torch.tensor([new for _, new in REQUESTS], device="cuda")
    # Requests interleave their physical pages, as a shared pool hands them out.
    page_table = (
        torch.arange(1, len(REQUESTS) * MAX_PAGES + 1, device="cuda", dtype=torch.int32)
        .view(MAX_PAGES, len(REQUESTS))
        .t()
        .contiguous()
    )
    return MSAV1PrefillPlan(
        cu_seqlens_q=torch.cat((q_lens.new_zeros(1), q_lens.cumsum(0))),
        seq_lens=torch.tensor([length for length, _ in REQUESTS], device="cuda"),
        page_table=page_table,
        total_q=int(q_lens.sum()),
        max_seqlen_q=int(q_lens.max()),
        max_seqlen_k=MAX_PAGES * PAGE,
        prefer_qmul4=qmul4,
        num_index_heads=kv_heads,
    )


def _padded_plan(kv_heads, max_tokens=1 << 20):
    with (
        envs.SGLANG_MINIMAX_M3_PREFILL_PAD_HEADS.override(True),
        envs.SGLANG_MINIMAX_M3_PREFILL_PAD_HEADS_MAX_TOKENS.override(max_tokens),
    ):
        return _plan(kv_heads, qmul4=True)


def _fp8(*shape, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=gen) * 0.3).to(
        torch.float8_e4m3fn
    )


def _topk(plan, index, kv_heads):
    return plan.run_indexer(
        _fp8(plan.total_q, kv_heads, 128, seed=1),
        index.get_key_buffer(0),
        index.get_scale_buffer(0),
        index.global_scale,
    ).clone()


def _attend(plan, main, q, topk):
    out = plan.run_attention(
        q,
        *main.get_kv_buffer(0),
        topk,
        sm_scale=128**-0.5,
        k_scale=main.get_k_scale_buffer(0),
        v_scale=main.get_v_scale_buffer(0),
        global_scale=main.global_scale,
    )
    torch.cuda.synchronize()
    return out


# One KV head is the TP8 rank; two check that each KV head's group pads on its own.
@pytest.mark.parametrize("kv_heads", [1, 2])
def test_padded_q4_prefill_matches_fallback_and_unpadded_kernel(kv_heads):
    main, index = _pools(kv_heads)
    padded_plan = _padded_plan(kv_heads)
    fallback_plan = _plan(kv_heads, qmul4=False)
    topk = _topk(fallback_plan, index, kv_heads)
    q = _fp8(padded_plan.total_q, kv_heads * 8, 128, seed=2)

    fallback = _attend(fallback_plan, main, q, topk)
    assert isinstance(fallback_plan.attention, msa_plan._PrefillAttentionWrapper)
    # Twice: the second call reuses the plan's padded query, as later layers do.
    for _ in range(2):
        padded = _attend(padded_plan, main, q, topk)
        assert isinstance(padded_plan.attention, msa_plan._PrefillAttentionQ4Wrapper)
        assert padded.shape == fallback.shape and padded.dtype == fallback.dtype
        assert padded.is_contiguous() and torch.isfinite(padded).all()
        # The kernels quantize K/V and the probabilities differently.
        error = (padded.float() - fallback.float()).norm() / fallback.float().norm()
        assert error.item() < 0.04

    # The pad heads must not reach the real ones: the kernel's own 16-head call
    # with other queries in their place returns the same real heads.
    full_q = _fp8(padded_plan.total_q, kv_heads, 16, 128, seed=3)
    full_q[:, :, :8] = q.view(-1, kv_heads, 8, 128)
    full = _attend(_plan(kv_heads, qmul4=True), main, full_q.flatten(1, 2), topk)
    torch.testing.assert_close(
        full.view(-1, kv_heads, 16, 128)[:, :, :8].flatten(1, 2),
        padded,
        rtol=0,
        atol=0,
    )


# Off by default, and on only up to the token limit (the batch here is 4619).
@pytest.mark.parametrize("padded", [None, 4618, 4619])
def test_prefill_at_8_heads_per_kv_keeps_fallback_outside_switch(padded):
    main, index = _pools(1)
    plan = _plan(1, qmul4=True) if padded is None else _padded_plan(1, padded)
    if padded == 4619:
        assert plan.pad_q4_heads
        return
    assert not plan.pad_q4_heads
    _attend(plan, main, _fp8(plan.total_q, 8, 128, seed=2), _topk(plan, index, 1))
    assert isinstance(plan.attention, msa_plan._PrefillAttentionWrapper)
