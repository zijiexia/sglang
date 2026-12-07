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
the rest up to 384 rows). Every decision reads host state only and is the same
on every rank.

``SGLANG_MINIMAX_M3_DEP_NORM_MXFP8=1`` is the same under attention DP with the
MegaMoE all-to-all, where each rank's MoE output is complete and the boundary
is a plain residual add + norm: the layer's input norm (:class:`DepInputNorm`)
runs one kernel that adds, norms and writes MXFP8, for the decode and
target-verify batches the layer arms it for.

``SGLANG_MINIMAX_M3_NORM_MXFP8_COMPARE=1`` also runs the stock kernels on eager
calls and logs the byte agreement: ``mxfp8_quantize`` of the kernel's BF16 norm,
and under DEP the stock add + norm on copies of the inputs as well.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import GemmaRMSNorm

logger = logging.getLogger(__name__)

_compare_calls: dict = {}
_declined: set = set()


def _log_this_compare(kind: str) -> bool:
    """The first 800 compares of a kind, then every 200th."""
    calls = _compare_calls[kind] = _compare_calls.get(kind, 0) + 1
    return calls <= 800 or calls % 200 == 0


def _decline(why: str) -> bool:
    if why not in _declined and len(_declined) < 32:
        _declined.add(why)
        logger.info("MiniMax-M3 DEP norm MXFP8 declined: %s", why)
    return False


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


def _early_release() -> bool:
    return envs.SGLANG_MINIMAX_M3_DEP_NORM_MXFP8_EARLY_RELEASE.get()


_sm_count: dict = {}


def _threads_per_row(x=None) -> int:
    """The flag's row width for the rows ``x``: a CTA per row is the faster
    geometry only while every row gets an SM in one pass, so a larger batch
    keeps FlashInfer's (0)."""
    width = envs.SGLANG_MINIMAX_M3_DEP_NORM_THREADS_PER_ROW.get()
    if width and x is not None:
        sms = _sm_count.get(x.device)
        if sms is None:
            props = torch.cuda.get_device_properties(x.device)
            sms = _sm_count[x.device] = props.multi_processor_count
        if x.shape[0] >= sms:
            return 0
    return width


def _fast_sum(width: int) -> bool:
    """SGLANG_MINIMAX_M3_DEP_NORM_FAST_SUM, for the one-row-per-CTA geometry."""
    return bool(width) and envs.SGLANG_MINIMAX_M3_DEP_NORM_FAST_SUM.get()


def dep_applies() -> bool:
    """Attention DP + MegaMoE all-to-all with the DEP flag set."""
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    return (
        envs.SGLANG_MINIMAX_M3_DEP_NORM_MXFP8.get()
        and is_dp_attention_enabled()
        and get_moe_a2a_backend().is_megamoe()
    )


class DepInputNorm(GemmaRMSNorm):
    """A sparse-attention layer's input norm under DEP. While armed with the
    layer (:meth:`arm`, around the attention boundary's prepare for decode and
    target-verify batches), the residual add + norm of 1-384 rows returns
    :class:`NormMxfp8Output` in place of the BF16 norm; ``x`` is not written.
    Every other call, and any batch the kernel does not take, is the stock
    norm. The decision reads host state only."""

    armed_for = None
    _usable: Optional[bool] = None
    _announced = False
    # SGLANG_MINIMAX_M3_DEP_NORM_ADD_SHARED: (MoE output, shared-expert output)
    # the previous layer's MoE left for this norm to add; see defer_shared.
    _deferred = None
    _announced_shared = False

    def defer_shared(self, routed, shared, forward_batch) -> bool:
        """Called by the previous layer's MegaMoE block in place of its
        ``routed + shared``: True when this norm's next call will add
        ``shared`` itself (the caller then returns ``routed`` as it is).
        Decode and target-verify batches of 1-128 BF16 rows only, the batches
        the layer arms this norm for. Host state only."""
        from sglang.kernels.ops.layernorm import add_rmsnorm_mxfp8_cute as kernel

        mode = forward_batch.forward_mode
        if (
            self._usable is False
            or not (mode.is_decode() or mode.is_target_verify())
            or not kernel.supports(routed, shared)
        ):
            return False
        if self._deferred is not None:
            raise RuntimeError(
                "MiniMax-M3 DEP norm: a deferred shared-expert output was never "
                "added (SGLANG_MINIMAX_M3_DEP_NORM_ADD_SHARED)"
            )
        object.__setattr__(self, "_deferred", (routed, shared))
        return True

    def take_deferred(self, x):
        """The shared-expert output owed to ``x``, or None; clears it."""
        deferred = self._deferred
        if deferred is None:
            return None
        object.__setattr__(self, "_deferred", None)
        routed, shared = deferred
        if x is not routed:
            # Anything but the MoE output itself would lack the shared expert.
            raise RuntimeError(
                "MiniMax-M3 DEP norm: the layer boundary did not hand the MoE "
                "output to the input norm unchanged; unset "
                "SGLANG_MINIMAX_M3_DEP_NORM_ADD_SHARED"
            )
        return shared

    def arm(self, layer) -> None:
        """``layer`` (None to disarm) as a plain attribute: assigning a module
        the usual way would register the layer as this norm's submodule."""
        object.__setattr__(self, "armed_for", layer)

    def _takes(self, layer, x, residual) -> bool:
        from sglang.kernels.ops.layernorm import add_rmsnorm_mxfp8_cute as kernel

        if self._usable is None:
            # After the weights are loaded: the GEMM's input contract is known.
            why = None
            if not _takes_mxfp8(layer):
                why = "the QKV + index GEMM does not take the 128x4 MXFP8 input"
            elif self.weight.dtype != torch.bfloat16:
                why = f"norm weight is {self.weight.dtype}"
            else:
                try:
                    shared = envs.SGLANG_MINIMAX_M3_DEP_NORM_ADD_SHARED.get()
                    for width in {0, _threads_per_row()}:
                        for add_shared in {False, shared}:
                            kernel.precompile(
                                x.shape[-1],
                                1.0,
                                x.device,
                                _early_release(),
                                width,
                                True,
                                add_shared,
                                _fast_sum(width),
                            )
                except Exception as e:  # noqa: BLE001 - any build failure declines
                    why = f"kernel build failed: {e!r}"
            self._usable = why is None
            if why is not None:
                _decline(f"layer {layer.layer_id}: {why}")
        if not self._usable:
            return False
        if x.shape[0] > kernel.MAX_ROWS:
            # Larger batches are the stock norm's, and the unfused front's.
            return _decline(f"more than {kernel.MAX_ROWS} rows")
        return kernel.supports(x, residual) or _decline(
            f"rows {tuple(x.shape)} {x.dtype}, contiguous "
            f"{x.is_contiguous()} / {residual.is_contiguous()}"
        )

    def forward(self, x, residual=None, post_residual_addition=None, **kwargs):
        layer = self.armed_for
        shared = self.take_deferred(x)
        if (
            layer is None
            or residual is None
            or post_residual_addition is not None
            or kwargs
            or not self._takes(layer, x, residual)
        ):
            if shared is not None:
                x = x + shared
            return super().forward(x, residual, post_residual_addition, **kwargs)
        from sglang.kernels.ops.layernorm.add_rmsnorm_mxfp8_cute import (
            add_rmsnorm_mxfp8,
        )

        if shared is not None and not DepInputNorm._announced_shared:
            DepInputNorm._announced_shared = True
            logger.info(
                "MiniMax-M3 DEP input norm adds the shared expert's output "
                "(first: layer %s, %d rows)",
                layer.layer_id,
                x.shape[0],
            )

        if not DepInputNorm._announced:
            DepInputNorm._announced = True
            logger.info(
                "MiniMax-M3 DEP input norm writes MXFP8 (first: layer %s, %d rows)",
                layer.layer_id,
                x.shape[0],
            )
        compare = (
            envs.SGLANG_MINIMAX_M3_NORM_MXFP8_COMPARE.get()
            and not torch.cuda.is_current_stream_capturing()
        )
        before = None
        if compare:
            before = (x.clone() if shared is None else x + shared, residual.clone())
        data, scales = add_rmsnorm_mxfp8(
            x,
            residual,
            self.weight.data,
            self.variance_epsilon,
            weight_bias=1.0,
            # The next launch is the QKV + index GEMM.
            early_release=_early_release(),
            threads_per_row=_threads_per_row(x),
            shared=shared,
            fast_sum=_fast_sum(_threads_per_row(x)),
        )
        if compare:
            normed, stock_residual = before
            super().forward(normed, stock_residual)
            same = (
                (residual.view(torch.int16) == stock_residual.view(torch.int16))
                .float()
                .mean()
                .item()
            )
            _log_compare(layer, normed, data, scales, f" residual same={same:.6f}")
        return NormMxfp8Output(data, scales), residual


class DepWideNorm(GemmaRMSNorm):
    """A Gemma norm under DEP whose residual add + norm of 1-384 rows runs one
    row per CTA (SGLANG_MINIMAX_M3_DEP_NORM_THREADS_PER_ROW threads). Same
    bytes as the stock norm, which takes every other call."""

    _usable: Optional[bool] = None
    _announced = False

    def _takes(self, x, residual) -> bool:
        from sglang.kernels.ops.layernorm import add_rmsnorm_mxfp8_cute as kernel

        if x.dim() != 2 or x.shape[0] > kernel.MAX_ROWS or not _threads_per_row(x):
            # Larger batches are the stock norm's: the same kernel geometry.
            return False
        if self._usable is None:
            why = None
            if self.weight.dtype != torch.bfloat16:
                why = f"norm weight is {self.weight.dtype}"
            else:
                try:
                    kernel.precompile(
                        x.shape[-1],
                        1.0,
                        x.device,
                        False,
                        _threads_per_row(),
                        False,
                        False,
                        _fast_sum(_threads_per_row()),
                    )
                except Exception as e:  # noqa: BLE001 - any build failure declines
                    why = f"kernel build failed: {e!r}"
            self._usable = why is None
            if why is not None:
                _decline(f"wide norm: {why}")
        return self._usable and kernel.supports(x, residual)

    def forward(self, x, residual=None, post_residual_addition=None, **kwargs):
        if (
            residual is None
            or post_residual_addition is not None
            or kwargs
            or not self._takes(x, residual)
        ):
            return super().forward(x, residual, post_residual_addition, **kwargs)
        from sglang.kernels.ops.layernorm.add_rmsnorm_mxfp8_cute import add_rmsnorm

        if not DepWideNorm._announced:
            DepWideNorm._announced = True
            logger.info(
                "MiniMax-M3 DEP norm: %d threads per row (first: %d rows)",
                _threads_per_row(),
                x.shape[0],
            )
        compare = (
            envs.SGLANG_MINIMAX_M3_NORM_MXFP8_COMPARE.get()
            and not torch.cuda.is_current_stream_capturing()
        )
        before = (x.clone(), residual.clone()) if compare else None
        add_rmsnorm(
            x,
            residual,
            self.weight.data,
            self.variance_epsilon,
            weight_bias=1.0,
            threads_per_row=_threads_per_row(),
            fast_sum=_fast_sum(_threads_per_row()),
        )
        if compare:
            _log_wide_compare(x, residual, *super().forward(*before))
        return x, residual


def _log_wide_compare(x, residual, stock_x, stock_residual) -> None:
    if not _log_this_compare("wide"):
        return
    same = [
        (a.view(torch.int16) == b.view(torch.int16)).float().mean().item()
        for a, b in ((x, stock_x), (residual, stock_residual))
    ]
    logger.info(
        "m3_norm_wide compare rows=%d norm same=%.6f residual same=%.6f",
        x.shape[0],
        *same,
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


def _log_compare(layer, normed, data, scales, extra: str = "") -> None:
    """Log the epilogue's (values, scales) against ``mxfp8_quantize`` of the
    BF16 norm ``normed``; both should be byte-identical."""
    if not _log_this_compare("mxfp8"):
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
        "(scale bytes %d vs %d)%s",
        layer.layer_id,
        rows,
        same,
        sf_same,
        a.numel(),
        b.numel(),
        extra,
    )
