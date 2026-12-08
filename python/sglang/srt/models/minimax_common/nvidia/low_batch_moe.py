"""Binds the low-batch routed MoE kernels to a ``MiniMaxM3MoE`` layer.

``SGLANG_MINIMAX_M3_LOW_BATCH_MOE=1`` sends the deferred-finalize calls of 1-32
rows of a tensor-parallel MiniMax-M3.1 NVFP4 layer (768 or 384 intermediate
columns per rank, TP4 or TP8) through
``sglang.kernels.ops.moe.minimax_m3_low_batch``: one front launch (routing,
per-token NVFP4 input, routing record), FC1 and FC2. Every other layer, call
or server configuration keeps the FlashInfer TRT-LLM-gen path.

``SGLANG_MINIMAX_M3_LOW_BATCH_MOE_COMPARE=1`` also runs the stock path on eager
(non-captured) calls and logs the finalized-output error.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.moe.minimax_m3_low_batch._record import (
    EXPERTS,
    HIDDEN,
    INTERMEDIATE_WIDTHS,
    MAX_ROWS,
    TOP_K,
)
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.kernels.ops.moe.minimax_m3_low_batch.runner import LowBatchRoutedMoe

logger = logging.getLogger(__name__)

# The kernels hard-code SwiGLU-OAI: gate * sigmoid(1.702 * gate) * (up + 1), both
# halves clamped at 7.
SWIGLU_ALPHA, SWIGLU_BETA, SWIGLU_LIMIT = 1.702, 1.0, 7.0

_logged: set[str] = set()
_compare_calls = 0


def enabled() -> bool:
    return envs.SGLANG_MINIMAX_M3_LOW_BATCH_MOE.get()


def _log_once(key: str, level: int, msg: str, *args) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.log(level, msg, *args)


def _layer_reason(moe) -> Optional[str]:
    """Why this layer's weights or routing do not fit the kernels, or None."""
    from sglang.kernels.arch import current_arch
    from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4MoE

    config, experts = moe.config, moe.experts
    scheme = getattr(experts, "scheme", None)
    if not (
        isinstance(scheme, MiniMaxM3Nvfp4MoE)
        and scheme.use_flashinfer_trtllm
        and not scheme.use_mega_moe_prefill
    ):
        return "experts are not NVFP4 on the flashinfer_trtllm_routed runner"
    cuda_arch = current_arch().cuda
    if cuda_arch is None or not cuda_arch.is_sm(10):
        return "not an SM100 GPU"
    if (
        config.num_local_experts,
        config.num_experts_per_tok,
        config.hidden_size,
    ) != (EXPERTS, TOP_K, HIDDEN):
        return "layer shape"
    if moe.e_score_correction_bias is None:
        return "no routing bias"
    if moe.num_fused_shared_experts:
        return "fused shared experts"
    topk = moe.topk.topk_config
    if (
        topk.scoring_func != "sigmoid"
        or not topk.renormalize
        or topk.use_grouped_topk
        or topk.num_shared_topk_slots
        or topk.custom_routing_function is not None
        or not topk.apply_routed_scaling_factor_on_output
        or getattr(moe.topk, "enable_waterfill", False)
    ):
        return "routing configuration"
    runner_config = experts.moe_runner_config
    if (
        getattr(experts, "_minimax_activation", None) != "swigluoai"
        or runner_config.gemm1_alpha != SWIGLU_ALPHA
        or runner_config.gemm1_beta != SWIGLU_BETA
        or (runner_config.gemm1_clamp_limit or runner_config.swiglu_limit)
        != SWIGLU_LIMIT
    ):
        return "activation is not SwiGLU-OAI with alpha 1.702 and limit 7"
    if envs.FLASHINFER_NVFP4_4OVER6.get():
        return "FLASHINFER_NVFP4_4OVER6 changes the activation quantization"
    if getattr(experts, "num_local_experts", EXPERTS) != EXPERTS:
        return "experts are sharded (EP)"
    w13, w2 = experts.w13_weight, experts.w2_weight
    columns = w2.shape[-1] * 2
    if columns not in INTERMEDIATE_WIDTHS:
        return f"{columns} intermediate columns per rank (TP4 and TP8 only)"
    if tuple(w13.shape) != (EXPERTS, 2 * columns, HIDDEN // 2) or w13.data_ptr() % 32:
        return f"w13 layout {tuple(w13.shape)}"
    if tuple(w2.shape) != (EXPERTS, HIDDEN, columns // 2) or w2.data_ptr() % 32:
        return f"w2 layout {tuple(w2.shape)}"
    up = getattr(experts, "g1_alphas_up", None)
    if up is not None and not torch.equal(up, experts.g1_alphas):
        return "w1 and w3 global scales differ"
    return None


def _server_reason(moe) -> Optional[str]:
    """Why the running server needs the stock routing, or None. The kernels
    return no expert ids, apply no placement map and no adapter."""
    from sglang.srt.eplb.expert_distribution import (
        _ExpertDistributionRecorderNoop,
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
    from sglang.srt.layers.moe.topk import routing_simulation_enabled
    from sglang.srt.runtime_context import get_exec, get_lora
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    if get_exec().moe.enable_eplb:
        return "EPLB"
    if not isinstance(
        get_global_expert_distribution_recorder(), _ExpertDistributionRecorderNoop
    ):
        return "expert distribution recording"
    if (
        ExpertLocationDispatchInfo.init_new(moe.layer_id, is_draft=moe.topk.is_draft)
        is not None
    ):
        return "expert placement"
    if routing_simulation_enabled():
        return "routing simulation"
    if (
        moe.topk.topk_config.allow_routed_experts_capture
        and get_global_experts_capturer() is not None
    ):
        return "routed-expert capture"
    if get_exec().deterministic.enable_deterministic_inference:
        return "deterministic inference"
    if get_lora().enable_lora:
        return "LoRA"
    return None


def get_low_batch_moe(moe, rows: int) -> Optional[LowBatchRoutedMoe]:
    """The layer's low-batch routed MoE for a call of ``rows`` rows, built on
    first use; None, with nothing launched, when the switch is off or the
    call, the layer or the server does not fit (logged once per reason)."""
    if not enabled() or not 0 < rows <= MAX_ROWS:
        return None
    reason = _server_reason(moe)
    if reason is not None:
        _log_once(
            f"server:{reason}",
            logging.WARNING,
            "MiniMax-M3 low-batch MoE not used: %s",
            reason,
        )
        return None
    built = getattr(moe, "_low_batch_moe", False)
    if built is not False:
        return built
    reason = _layer_reason(moe)
    if reason is not None:
        logger.warning(
            "MiniMax-M3 low-batch MoE off for layer %s: %s", moe.layer_id, reason
        )
        moe._low_batch_moe = None
        return None
    from sglang.kernels.ops.moe.minimax_m3_low_batch.runner import LowBatchRoutedMoe

    e = moe.experts
    moe._low_batch_moe = LowBatchRoutedMoe(
        e.w13_weight.data,
        e.w13_weight_scale.data,
        e.w2_weight.data,
        e.w2_weight_scale.data,
        e.g1_alphas.data,
        e.g2_alphas.data,
        moe.e_score_correction_bias.data,
        moe.routed_scaling_factor,
    )
    return moe._low_batch_moe


def log_first_run(moe, low_batch, rows: int, capture: bool) -> None:
    """One line per process when the kernels first run, so a served run shows
    the path executing and not only the switch being set."""
    _log_once(
        "first_run",
        logging.INFO,
        "MiniMax-M3 low-batch MoE running (front + FC1 + FC2): first call at "
        "layer=%s rows=%d intermediate_columns=%d cuda_graph_capture=%s",
        moe.layer_id,
        rows,
        low_batch.columns,
        capture,
    )


def _finalize(gemm2, weights, permuted) -> torch.Tensor:
    m, k = weights.shape
    rows = gemm2[permuted.reshape(-1).long()].view(m, k, -1).float()
    return (rows * weights.float().unsqueeze(-1)).sum(1)


def log_compare(moe, rows: int, out, ref) -> None:
    """Finalized low-batch output ``out`` against the stock deferred output."""
    global _compare_calls
    k = out[1].shape[1]
    a = _finalize(*out)
    b = _finalize(
        ref.gemm2_out.view(-1, ref.gemm2_out.shape[-1]),
        ref.expert_weights.view(-1, k)[:rows],
        ref.expanded_idx_to_permuted_idx.view(-1, k)[:rows],
    )
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    _compare_calls += 1
    if _compare_calls <= 200 or cos < 0.999:
        logger.info(
            "low-batch MoE compare layer=%s rows=%d max_abs=%.4g ref_max=%.4g cos=%.6f",
            moe.layer_id,
            rows,
            (a - b).abs().max().item(),
            b.abs().max().item(),
            cos,
        )
