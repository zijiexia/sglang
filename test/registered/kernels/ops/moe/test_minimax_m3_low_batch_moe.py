"""MiniMax-M3 low-batch routed MoE kernels (SM100 only).

Random NVFP4 weights in the TRT-LLM-gen layout, at both intermediate widths
the kernels are built for (768 columns per rank at TP4, 384 at TP8) and each
row count. Checks the routing weights (renormalized top-4 times the routed
scale), the permuted indices, and the finalized output against the stock
FlashInfer TRT-LLM-gen path on the same weights and routing.
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

EXPERTS, HIDDEN, TOP_K = 128, 6144, 4
ROUTED_SCALE = 2.0
SWIGLU_ALPHA, SWIGLU_LIMIT = 1.702, 7.0
ROWS = (1, 7, 8, 16, 24, 32)


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


def _finalize(out, weights, permuted) -> torch.Tensor:
    rows = out[permuted.reshape(-1).long()].view(*weights.shape, -1).float()
    return (rows * weights.float().unsqueeze(-1)).sum(1)


class _Layer:
    """One layer's random weights at ``columns`` intermediate columns."""

    def __init__(self, columns: int):
        from sglang.kernels.ops.moe.minimax_m3_low_batch.runner import (
            LowBatchRoutedMoe,
        )

        d, e, h, i = "cuda", EXPERTS, HIDDEN, columns
        gen = torch.Generator(device=d).manual_seed(columns)

        def codes(*shape):
            return torch.randint(
                0, 256, shape, dtype=torch.uint8, device=d, generator=gen
            )

        self.columns = columns
        self.w13 = codes(e, 2 * i, h // 2)
        self.w13_scale = torch.full(
            (e, 2 * i, h // 16), 0x38, dtype=torch.uint8, device=d
        )
        self.w2 = codes(e, h, i // 2)
        self.w2_scale = torch.full((e, h, i // 16), 0x38, dtype=torch.uint8, device=d)
        # Per expert, so a wrong expert's scale shows in the output.
        self.alpha1 = 1e-3 * (1 + torch.rand(e, device=d, generator=gen))
        self.alpha2 = 1e-3 * (1 + torch.rand(e, device=d, generator=gen))
        self.bias = torch.randn(e, device=d, generator=gen) * 0.01
        self.gen = gen
        self.moe = LowBatchRoutedMoe(
            self.w13,
            self.w13_scale,
            self.w2,
            self.w2_scale,
            self.alpha1,
            self.alpha2,
            self.bias,
            ROUTED_SCALE,
        )

    def inputs(self, rows: int):
        x = torch.randn(rows, HIDDEN, device="cuda", generator=self.gen)
        logits = torch.randn(rows, EXPERTS, device="cuda", generator=self.gen)
        return x.to(torch.bfloat16), logits

    def routing(self, logits: torch.Tensor):
        """Top-4 of sigmoid(logit) + bias; the unbiased scores renormalized,
        times the routed scale."""
        scores = torch.sigmoid(logits)
        ids = (scores + self.bias).topk(TOP_K, dim=1).indices
        s = scores.gather(1, ids)
        return ids, ROUTED_SCALE * s / s.sum(1, keepdim=True)

    def stock(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor):
        """The FlashInfer TRT-LLM-gen routed MoE as the server calls it
        (per-token NVFP4 activations, SwiGLU-OAI), finalized."""
        from flashinfer import SfLayout, nvfp4_quantize
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
        from flashinfer.fused_moe.core import ActivationType

        rows = x.shape[0]
        d = x.device
        inv = torch.full((1,), 1.0 / (448.0 * 6.0), dtype=torch.float32, device=d)
        quant, scales, per_token = nvfp4_quantize(
            x,
            inv,
            sfLayout=SfLayout.layout_linear,
            per_token_activation=True,
            backend="cute-dsl",
        )

        result = trtllm_fp4_block_scale_routed_moe(
            topk_ids=(
                ids.to(torch.int32).contiguous(),
                weights.to(torch.bfloat16).contiguous(),
            ),
            routing_bias=None,
            hidden_states=quant.reshape(rows, HIDDEN // 2),
            hidden_states_scale=scales.view(torch.float8_e4m3fn).reshape(rows, -1),
            hidden_states_scale_layout=SfLayout.layout_linear,
            gemm1_weights=self.w13,
            gemm1_weights_scale=self.w13_scale.view(torch.float8_e4m3fn),
            gemm1_bias=None,
            gemm1_alpha=torch.full_like(self.alpha1, SWIGLU_ALPHA),
            # The stock kernel takes beta and the clamp limit in raw
            # accumulator units (before the GEMM1 output scale).
            gemm1_beta=1.0 / self.alpha1,
            gemm1_clamp_limit=SWIGLU_LIMIT / self.alpha1,
            gemm2_weights=self.w2,
            gemm2_weights_scale=self.w2_scale.view(torch.float8_e4m3fn),
            gemm2_bias=None,
            output1_scale_scalar=self.alpha1,
            output1_scale_gate_scalar=self.alpha1,
            output2_scale_scalar=self.alpha2,
            per_token_scale=per_token,
            num_experts=EXPERTS,
            top_k=TOP_K,
            n_group=0,
            topk_group=0,
            intermediate_size=self.columns,
            local_expert_offset=0,
            local_num_experts=EXPERTS,
            routed_scaling_factor=None,
            routing_method_type=1,
            do_finalize=True,
            activation_type=ActivationType.Swiglu.value,
            tune_max_num_tokens=max(8, 1 << (rows - 1).bit_length()),
            enable_pdl=False,
            output=torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=d),
        )
        return result[0].float()


@unittest.skipUnless(_sm100(), "needs an SM100 GPU")
class TestMiniMaxM3LowBatchMoe(CustomTestCase):
    layers: dict = {}

    @classmethod
    def layer(cls, columns: int) -> _Layer:
        if columns not in cls.layers:
            cls.layers[columns] = _Layer(columns)
        return cls.layers[columns]

    def _cases(self):
        from sglang.kernels.ops.moe.minimax_m3_low_batch._record import (
            INTERMEDIATE_WIDTHS,
        )

        self.assertEqual(set(INTERMEDIATE_WIDTHS), {768, 384})
        return [(c, rows) for c in INTERMEDIATE_WIDTHS for rows in ROWS]

    def test_routing(self):
        for columns, rows in self._cases():
            with self.subTest(columns=columns, rows=rows):
                layer = self.layer(columns)
                x, logits = layer.inputs(rows)
                out, weights, permuted = layer.moe.run(x, logits)
                torch.cuda.synchronize()
                self.assertEqual(tuple(weights.shape), (rows, TOP_K))
                _, ref = layer.routing(logits)
                torch.testing.assert_close(
                    weights.float().sort(1).values,
                    ref.sort(1).values,
                    atol=2e-2,
                    rtol=0,
                )
                flat = permuted.reshape(-1).long()
                self.assertEqual(flat.unique().numel(), rows * TOP_K)
                self.assertTrue(bool((flat < out.shape[0]).all()))
                self.assertTrue(bool(torch.isfinite(out[flat]).all()))

    def test_against_stock(self):
        for columns, rows in self._cases():
            with self.subTest(columns=columns, rows=rows):
                layer = self.layer(columns)
                x, logits = layer.inputs(rows)
                got = _finalize(*layer.moe.run(x, logits))
                ref = layer.stock(x, *layer.routing(logits))
                torch.cuda.synchronize()
                self.assertGreater(float(ref.abs().max()), 0.0)
                cos = torch.nn.functional.cosine_similarity(
                    got.flatten(), ref.flatten(), dim=0
                ).item()
                self.assertGreater(cos, 0.999)
                # Per row: a row of the wrong tile or expert would not hide
                # in the batch's cosine.
                row_cos = torch.nn.functional.cosine_similarity(got, ref, dim=1)
                self.assertGreater(float(row_cos.min()), 0.995)

    def test_rows_independent_of_batch(self):
        """A token's finalized output is the same alone as in a 32-row batch
        (each row has its own per-token scales and token tiles)."""
        for columns in (768, 384):
            with self.subTest(columns=columns):
                layer = self.layer(columns)
                x, logits = layer.inputs(32)
                full = _finalize(*layer.moe.run(x, logits))
                one = _finalize(*layer.moe.run(x[:1].contiguous(), logits[:1]))
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(full[:1], one))

    def test_cuda_graph_replay(self):
        """A captured call replays on new inputs with the eager result."""
        for columns in (768, 384):
            with self.subTest(columns=columns):
                layer = self.layer(columns)
                x, logits = layer.inputs(16)
                want = _finalize(*layer.moe.run(x, logits))
                static_x, static_logits = torch.zeros_like(x), torch.zeros_like(logits)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = layer.moe.run(static_x, static_logits)
                static_x.copy_(x)
                static_logits.copy_(logits)
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(_finalize(*out), want))

    def test_unsupported_width(self):
        from sglang.kernels.ops.moe.minimax_m3_low_batch import runner

        with self.assertRaises(KeyError):
            runner._fc2(0, 192, False)


if __name__ == "__main__":
    unittest.main()
