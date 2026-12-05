"""The QKV + index GEMM with the fused epilogue
(``SGLANG_MINIMAX_M3_QKV_FUSED_EPILOGUE``) against the chain it replaces.

The reference is the plain MXFP8 GEMM on the same quantized rows, then the
grouped head norms + RoPE with FP8 Q and the NVFP4 store into a pool laid out
as SGLang's MiniMax-M3.1 page rows. The fused kernel must give the same BF16
projection (its test-only raw output), the same FP8 Q / index-Q and every byte
of both caches, for a rank that holds the whole attention (64 query, 4 KV and
4 index-Q heads) and for the TP4 geometry. One SM100 GPU, no model:

    python3 -m pytest test/manual/minimax_m3/test_qkv_fused_epilogue.py -q
"""

from __future__ import annotations

import pytest
import torch

D, PAGE, ROT, K = 128, 128, 64, 6144
MAX_POS, PAGES, EPS = 4096, 8, 1e-6
GEOMETRIES = {"attn_dp": (64, 4, 4), "tp4": (16, 1, 1)}
# both tile configurations (<= 64 rows, more), a single row, odd counts
ROWS = [1, 8, 33, 64, 65, 96, 128]

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="needs an SM100 GPU",
)


class _Pool:
    """One layer's page rows: main [K codes | K scales | V codes | V scales]
    with a head axis, index [codes | scales]; the views are strided inside the
    wider rows. The fill must survive wherever nothing is stored."""

    def __init__(self, nkv: int):
        b, s = nkv * PAGE * D // 2, nkv * PAGE * 8
        self.main = torch.full((PAGES, 2 * (b + s)), 0xA5, dtype=torch.uint8).cuda()
        self.index = torch.full((PAGES, PAGE * 72), 0xA5, dtype=torch.uint8).cuda()
        m, i, ib = self.main, self.index, PAGE * D // 2
        self.bufs = (
            m[:, :b].view(PAGES, nkv, PAGE, D // 2),
            m[:, b : b + s].view(PAGES, nkv, PAGE, 8),
            m[:, b + s : 2 * b + s].view(PAGES, nkv, PAGE, D // 2),
            m[:, 2 * b + s :].view(PAGES, nkv, PAGE, 8),
            i[:, :ib].view(PAGES, PAGE, D // 2),
            i[:, ib:].view(PAGES, PAGE, 8),
        )


@pytest.fixture(scope="module", params=list(GEOMETRIES))
def model(request):
    """A random fused projection weight (MXFP8) and the constants around it."""
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    nq, nkv, niq = GEOMETRIES[request.param]
    heads = nq + 2 * nkv + niq + 1
    g = torch.Generator(device="cuda").manual_seed(7)
    w = torch.randn(heads * D, K, generator=g, device="cuda") * 0.02
    # head rows of very different size, so block scales and saturation vary
    w *= torch.exp2(torch.randn(heads * D, 1, generator=g, device="cuda"))
    wq, wsf = flashinfer_mxfp8_quantize(
        w.bfloat16(), is_sf_swizzled_layout=True, alignment=32
    )
    norm_w = [
        (torch.randn(D, generator=g, device="cuda") * 0.1).bfloat16() for _ in range(4)
    ]
    inv = 1.0 / (10000 ** (torch.arange(0, ROT, 2, device="cuda").float() / ROT))
    ang = torch.arange(MAX_POS, device="cuda").float()[:, None] * inv[None, :]
    cos_sin = torch.cat((ang.cos(), ang.sin()), dim=-1).contiguous()
    groups = [
        (norm_w[0], 0, nq),
        (norm_w[1], nq, nkv),
        (norm_w[2], nq + 2 * nkv, niq),
        (norm_w[3], nq + 2 * nkv + niq, 1),
    ]
    return dict(
        nq=nq, nkv=nkv, niq=niq, wq=wq, wsf=wsf, norm_w=norm_w, cos_sin=cos_sin,
        groups=groups,
    )  # fmt: skip


def _rows(rows: int, seed: int):
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, K, generator=g, device="cuda")
    x *= torch.exp2(torch.randn(1, K, generator=g, device="cuda") * 2)
    if rows > 2:
        x[1] *= 1e-4  # tiny projections: NVFP4 scales that underflow
        x[2] *= 300  # large ones
    xq, xsf = flashinfer_mxfp8_quantize(
        x.bfloat16(), is_sf_swizzled_layout=True, alignment=32
    )
    positions = torch.randint(0, MAX_POS, (rows,), generator=g, device="cuda")
    slots = torch.randperm(PAGES * PAGE, generator=g, device="cuda")[:rows]
    return xq, xsf, positions, slots


def _fp8(rows, heads):
    return torch.zeros(rows, heads, D, dtype=torch.float8_e4m3fn, device="cuda")


def _stock(m, xq, xsf, positions, slots, gs: float):
    from sglang.kernels.ops.attention.minimax_qknorm_rope import (
        minimax_qknorm_rope_grouped_fp8,
    )
    from sglang.kernels.ops.kvcache.nvfp4_store_kv_index import nvfp4_store_kv_index
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mm_mxfp8

    nq, nkv, niq = m["nq"], m["nkv"], m["niq"]
    rows = xq.shape[0]
    raw = flashinfer_mm_mxfp8(
        xq, m["wq"].t(), xsf, m["wsf"], out_dtype=torch.bfloat16, backend="cute-dsl"
    )
    qkv = raw.clone()
    q8, iq8 = _fp8(rows, nq), _fp8(rows, niq)
    minimax_qknorm_rope_grouped_fp8(
        qkv, m["groups"], m["cos_sin"], positions, EPS,
        fp8_a=q8, group_a=0, fp8_b=iq8, group_b=2,
    )  # fmt: skip
    pool = _Pool(nkv)
    nvfp4_store_kv_index(
        qkv[:, nq * D : (nq + nkv) * D].reshape(rows, nkv, D),
        qkv[:, (nq + nkv) * D : (nq + 2 * nkv) * D].reshape(rows, nkv, D),
        qkv[:, -D:],
        *pool.bufs,
        slots,
        torch.full((1,), gs, device="cuda"),
        page_size=PAGE,
    )
    return raw, q8, iq8, pool


def _fused(m, xq, xsf, positions, slots, gs: float):
    from sglang.kernels.ops.attention.minimax_qkv_fused_epilogue import (
        cache_layout_ok,
        minimax_qkv_fused_epilogue,
    )

    nq, nkv, niq = m["nq"], m["nkv"], m["niq"]
    rows = xq.shape[0]
    heads = nq + 2 * nkv + niq + 1
    raw = torch.zeros(rows, heads * D, dtype=torch.bfloat16, device="cuda")
    q8, iq8 = _fp8(rows, nq), _fp8(rows, niq)
    pool = _Pool(nkv)
    k, ks, v, vs, ik, iks = pool.bufs
    assert cache_layout_ok((k, ks, v, vs), (ik, iks), nkv)
    minimax_qkv_fused_epilogue(
        xq, xsf, m["wq"], m["wsf"], m["norm_w"], m["cos_sin"], positions, EPS,
        nq=nq, nkv=nkv, niq=niq, fp8_q=q8, fp8_idx_q=iq8,
        k_payload=k, k_scale=ks, v_payload=v, v_scale=vs,
        idx_k_payload=ik, idx_k_scale=iks, indices=slots,
        global_scale=torch.full((1,), gs, device="cuda"),
        raw_out=raw,
    )  # fmt: skip
    return raw, q8, iq8, pool


def _diff(a, b) -> int:
    """Bytes that differ."""
    a, b = a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    return int((a != b).sum().item())


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("gs", [1.0, 0.37])
def test_matches_unfused_chain(model, rows: int, gs: float):
    nq, nkv = model["nq"], model["nkv"]
    xq, xsf, positions, slots = _rows(rows, 100 * rows + nq)
    want = _stock(model, xq, xsf, positions, slots, gs)
    got = _fused(model, xq, xsf, positions, slots, gs)
    torch.cuda.synchronize()
    parts = {
        "projection": _diff(got[0], want[0]),
        "Q": _diff(got[1], want[1]),
        "index-Q": _diff(got[2], want[2]),
        "main cache": _diff(got[3].main, want[3].main),
        "index cache": _diff(got[3].index, want[3].index),
    }
    assert not any(parts.values()), parts
    # the store did write: the slots no longer hold the fill
    p, r = slots // PAGE, slots % PAGE
    for h in range(nkv):
        assert not bool((got[3].bufs[1][p, h, r] == 0xA5).all())
        assert not bool((got[3].bufs[3][p, h, r] == 0xA5).all())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-x"]))
