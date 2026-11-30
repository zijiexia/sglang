# SPDX-License-Identifier: Apache-2.0
"""The attention-input norm of a MiniMax-M3 decode layer, written as MXFP8.

``SGLANG_MINIMAX_M3_NORM_MXFP8=1``: when the previous MoE layer hands off its
finalize, the push-plane boundary kernel (finalize + all-reduce + residual add
+ Gemma RMSNorm) also writes the normed row as the MXFP8 input of the fused
QKV + index GEMM, so the GEMM does not launch ``mxfp8_quantize`` on it. The
kernel quantizes the BF16-rounded norm, which gives the bytes the standalone
quantize would. No new exchange between ranks: it is the same kernel with one
more epilogue.

The hook sits in the boundary's ``attn_front`` slot, behind the fused front
when that is enabled too (the front takes the batches it serves; this takes
the rest up to 128 rows). Every decision reads host state only and is the same
on every rank.

``SGLANG_MINIMAX_M3_NORM_MXFP8_COMPARE=1`` also runs ``mxfp8_quantize`` on the
kernel's BF16 norm on eager calls and logs the agreement.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_compare_calls = 0


def enabled() -> bool:
    return envs.SGLANG_MINIMAX_M3_NORM_MXFP8.get()


@dataclass
class NormMxfp8Output:
    """The attention input in place of the normed BF16 rows: E4M3 values
    ``[rows, hidden]`` and UE8M0 scales in FlashInfer's 128x4 swizzle."""

    data: torch.Tensor
    scales: torch.Tensor
    is_norm_mxfp8_output = True  # read by MiniMaxM3Attention.forward_prepare

    @property
    def shape(self):
        return self.data.shape

    def linear_input(self):
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

        return Mxfp8SwizzledInput(self.data, self.scales)


def _takes_mxfp8(layer) -> bool:
    """Whether the layer's attention reads its input only through a fused
    QKV + index GEMM that accepts the 128x4 producer contract."""
    proj = layer.self_attn._fused_qkv_index
    if proj is None:
        return False
    qm = proj._qm
    backend = getattr(qm, "mxfp8_dense_backend", None)
    return bool(
        getattr(qm, "use_mxfp8", False)
        and not getattr(qm, "use_marlin", False)
        and backend is not None
        and (backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl())
        and proj.weight.dtype == torch.float8_e4m3fn
        and hasattr(proj, "weight_scale_inv_swizzled")
    )


def attn_front(layer, fusion, fallback: Optional[Callable] = None) -> Callable:
    """The ``attn_front`` hook of ``layer``'s boundary ``fusion``: ``fallback``
    (the fused front, if any) first, then the MXFP8-writing boundary kernel.
    Returns (attention input, residual) or None for the stock boundary."""
    from sglang.kernels.ops.communication.all_reduce_fusion import (
        MXFP8_NORM_MAX_ROWS,
        moe_finalize_all_reduce_residual_norm_mxfp8,
    )
    from sglang.srt.layers.layer_boundary.fusions.custom_all_reduce_fusion import (
        _bf16_norm_gamma,
        finalize_two_shot,
    )
    from sglang.srt.runtime_context import get_parallel

    norm = layer.input_layernorm
    hidden = fusion.hidden_size

    def run(owed, residual, forward_batch):
        if fallback is not None:
            out = fallback(owed, residual, forward_batch)
            if out is not None:
                return out
        rows = owed.m
        gamma = _bf16_norm_gamma(norm)
        if not (
            0 < rows <= MXFP8_NORM_MAX_ROWS
            and gamma is not None
            and residual is not None
            and residual.dtype == torch.bfloat16
            and owed.routed_output.dtype == torch.bfloat16
            and (
                owed.gated_shared_output is None
                or owed.gated_shared_output.dtype == torch.bfloat16
            )
            and _takes_mxfp8(layer)
        ):
            return None
        normed, residual_out, data, scales = (
            moe_finalize_all_reduce_residual_norm_mxfp8(
                owed.routed_output,
                owed.permuted_indices.reshape(-1),
                owed.expert_weights,
                owed.expert_weights.shape[1],
                owed.gated_shared_output,
                residual,
                gamma,
                norm.variance_epsilon,
                world_size=get_parallel().tp_size,
                hidden_dim=hidden,
                # A fresh residual, as the stock boundary's.
                residual_out=torch.empty_like(residual),
                # The next launch is the QKV + index GEMM, which waits for
                # this kernel before it reads its input.
                early_release=envs.SGLANG_MINIMAX_M3_FINALIZE_EARLY_RELEASE.get(),
                two_shot=finalize_two_shot(rows),
            )
        )
        if (
            envs.SGLANG_MINIMAX_M3_NORM_MXFP8_COMPARE.get()
            and not torch.cuda.is_current_stream_capturing()
        ):
            _log_compare(layer, normed, data, scales)
        return NormMxfp8Output(data, scales), residual_out

    return run


def _log_compare(layer, normed, data, scales) -> None:
    """Log the epilogue's (values, scales) against ``mxfp8_quantize`` of the
    same BF16 norm; both should be byte-identical."""
    global _compare_calls
    _compare_calls += 1
    if _compare_calls > 800 and _compare_calls % 200:
        return
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    ref, ref_sf = flashinfer_mxfp8_quantize(
        normed, is_sf_swizzled_layout=True, alignment=32
    )
    rows = normed.shape[0]
    same = (data.view(torch.uint8) == ref.view(torch.uint8)).float().mean().item()
    a = scales.view(torch.uint8).reshape(-1)
    b = ref_sf.view(torch.uint8).reshape(-1)
    n = min(a.numel(), b.numel())
    sf_same = (a[:n] == b[:n]).float().mean().item()
    logger.info(
        "m3_norm_mxfp8 compare layer=%s rows=%d values same=%.6f scales same=%.6f "
        "(scale bytes %d vs %d)",
        layer.layer_id,
        rows,
        same,
        sf_same,
        a.numel(),
        b.numel(),
    )
