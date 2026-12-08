"""Unit tests for the MiniMax-M3 low-batch routed MoE gate
(SGLANG_MINIMAX_M3_LOW_BATCH_MOE) -- no server, no model loading, no kernel."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import sys
import unittest
from contextlib import nullcontext
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.moe.minimax_m3_low_batch import _record
from sglang.srt.environ import envs
from sglang.srt.eplb import expert_distribution
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.layers.layer_boundary.fusions.moe_finalize import MoeDeferredFinalize
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4MoE
from sglang.srt.models import minimax_m3
from sglang.srt.models.minimax_common.nvidia import low_batch_moe
from sglang.test.test_utils import CustomTestCase

EXPERTS, HIDDEN, TOP_K = 128, 6144, 4
RUNNER_MODULE = "sglang.kernels.ops.moe.minimax_m3_low_batch.runner"


def _aligned(*shape):
    """A uint8 tensor whose storage starts on a 32-byte boundary."""
    size = 1
    for dim in shape:
        size *= dim
    raw = torch.zeros(size + 32, dtype=torch.uint8)
    offset = -raw.data_ptr() % 32
    return raw[offset : offset + size].view(*shape)


def _scheme(**overrides):
    scheme = object.__new__(MiniMaxM3Nvfp4MoE)
    scheme.use_flashinfer_trtllm = True
    scheme.use_mega_moe_prefill = False
    for key, value in overrides.items():
        setattr(scheme, key, value)
    return scheme


def _moe(columns=768, **topk_overrides):
    topk_config = SimpleNamespace(
        scoring_func="sigmoid",
        renormalize=True,
        use_grouped_topk=False,
        num_shared_topk_slots=0,
        custom_routing_function=None,
        apply_routed_scaling_factor_on_output=True,
        allow_routed_experts_capture=True,
    )
    for key, value in topk_overrides.items():
        setattr(topk_config, key, value)
    alphas = torch.ones(EXPERTS)
    return SimpleNamespace(
        layer_id=3,
        config=SimpleNamespace(
            num_local_experts=EXPERTS, num_experts_per_tok=TOP_K, hidden_size=HIDDEN
        ),
        e_score_correction_bias=SimpleNamespace(data=torch.zeros(EXPERTS)),
        num_fused_shared_experts=0,
        routed_scaling_factor=2.0,
        topk=SimpleNamespace(
            topk_config=topk_config, is_draft=False, enable_waterfill=False
        ),
        experts=SimpleNamespace(
            scheme=_scheme(),
            _minimax_activation="swigluoai",
            moe_runner_config=SimpleNamespace(
                gemm1_alpha=1.702,
                gemm1_beta=1.0,
                gemm1_clamp_limit=7.0,
                swiglu_limit=None,
            ),
            num_local_experts=EXPERTS,
            w13_weight=_aligned(EXPERTS, 2 * columns, HIDDEN // 2),
            w13_weight_scale=_aligned(EXPERTS, 2 * columns, HIDDEN // 16),
            w2_weight=_aligned(EXPERTS, HIDDEN, columns // 2),
            w2_weight_scale=_aligned(EXPERTS, HIDDEN, columns // 16),
            g1_alphas=alphas,
            g1_alphas_up=alphas.clone(),
            g2_alphas=alphas.clone(),
        ),
    )


class TestLowBatchMoeBinding(CustomTestCase):
    """low_batch_moe.get_low_batch_moe: which layers and servers take the kernels."""

    def _reset(self):
        low_batch_moe._logged.clear()
        self.exec = SimpleNamespace(
            moe=SimpleNamespace(enable_eplb=False),
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
        )
        self.lora = SimpleNamespace(enable_lora=False)
        self.arch = SimpleNamespace(cuda=SimpleNamespace(is_sm=lambda major: True))

    def setUp(self):
        self._reset()
        self.runner = mock.Mock()
        fake_runner = ModuleType(RUNNER_MODULE)
        fake_runner.LowBatchRoutedMoe = self.runner
        patches = [
            mock.patch.dict(sys.modules, {RUNNER_MODULE: fake_runner}),
            mock.patch("sglang.kernels.arch.current_arch", lambda: self.arch),
            mock.patch("sglang.srt.runtime_context.get_exec", lambda: self.exec),
            mock.patch("sglang.srt.runtime_context.get_lora", lambda: self.lora),
            mock.patch.object(
                expert_distribution,
                "get_global_expert_distribution_recorder",
                return_value=expert_distribution._ExpertDistributionRecorderNoop(),
            ),
            mock.patch.object(
                ExpertLocationDispatchInfo, "init_new", return_value=None
            ),
            mock.patch(
                "sglang.srt.layers.moe.topk.routing_simulation_enabled",
                return_value=False,
            ),
            mock.patch(
                "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
                return_value=None,
            ),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def _get(self, moe, rows=8, *, switch=True):
        with envs.SGLANG_MINIMAX_M3_LOW_BATCH_MOE.override(switch):
            return low_batch_moe.get_low_batch_moe(moe, rows)

    def test_off_by_default(self):
        self.assertFalse(envs.SGLANG_MINIMAX_M3_LOW_BATCH_MOE.get())
        self.assertFalse(envs.SGLANG_MINIMAX_M3_LOW_BATCH_MOE_COMPARE.get())
        moe = _moe()
        self.assertIsNone(self._get(moe, switch=False))
        self.runner.assert_not_called()
        self.assertFalse(hasattr(moe, "_low_batch_moe"))

    def test_binds_the_layer_weights_once(self):
        for columns in (768, 384):
            with self.subTest(columns=columns):
                self.runner.reset_mock()
                moe = _moe(columns)
                got = self._get(moe)
                self.assertIs(got, self.runner.return_value)
                self.assertIs(self._get(moe, rows=32), got)
                self.runner.assert_called_once()
                args = self.runner.call_args.args
                e = moe.experts
                for arg, want in zip(
                    args,
                    (
                        e.w13_weight,
                        e.w13_weight_scale,
                        e.w2_weight,
                        e.w2_weight_scale,
                        e.g1_alphas,
                        e.g2_alphas,
                        moe.e_score_correction_bias.data,
                    ),
                ):
                    self.assertEqual(arg.data_ptr(), want.data_ptr())
                self.assertEqual(args[7], 2.0)

    def test_row_counts_outside_the_kernels(self):
        moe = _moe()
        for rows in (0, 33, 4096):
            self.assertIsNone(self._get(moe, rows))
        self.runner.assert_not_called()
        # Not a property of the layer: a later small call still binds.
        self.assertIsNotNone(self._get(moe, 1))

    def test_layers_the_kernels_do_not_cover(self):
        def not_sm100(moe):
            self.arch = SimpleNamespace(cuda=SimpleNamespace(is_sm=lambda major: False))

        def not_cuda(moe):
            self.arch = SimpleNamespace(cuda=None)

        def misaligned(moe):
            w13 = moe.experts.w13_weight
            moe.experts.w13_weight = torch.zeros(w13.numel() + 1, dtype=torch.uint8)[
                1:
            ].view(w13.shape)
            if moe.experts.w13_weight.data_ptr() % 32 == 0:
                self.skipTest("allocator returned a 32-byte-aligned odd offset")

        cases = {
            "other quantization": lambda m: setattr(m.experts, "scheme", object()),
            "marlin experts": lambda m: setattr(
                m.experts, "scheme", _scheme(use_flashinfer_trtllm=False)
            ),
            "MegaMoE prefill": lambda m: setattr(
                m.experts, "scheme", _scheme(use_mega_moe_prefill=True)
            ),
            "not SM100": not_sm100,
            "not CUDA": not_cuda,
            "hidden size": lambda m: setattr(m.config, "hidden_size", 4096),
            "expert count": lambda m: setattr(m.config, "num_local_experts", 256),
            "top-k": lambda m: setattr(m.config, "num_experts_per_tok", 8),
            "no routing bias": lambda m: setattr(m, "e_score_correction_bias", None),
            "fused shared experts": lambda m: setattr(m, "num_fused_shared_experts", 1),
            "waterfill": lambda m: setattr(m.topk, "enable_waterfill", True),
            "swiglu": lambda m: setattr(m.experts, "_minimax_activation", "swiglu"),
            "alpha": lambda m: setattr(m.experts.moe_runner_config, "gemm1_alpha", 1.0),
            "beta": lambda m: setattr(m.experts.moe_runner_config, "gemm1_beta", 0.0),
            "limit": lambda m: setattr(
                m.experts.moe_runner_config, "gemm1_clamp_limit", 10.0
            ),
            "EP shard": lambda m: setattr(m.experts, "num_local_experts", 32),
            "misaligned w13": misaligned,
            "untied alphas": lambda m: m.experts.g1_alphas_up.mul_(2),
        }
        for name, change in cases.items():
            with self.subTest(name):
                self._reset()
                moe = _moe()
                change(moe)
                with self.assertLogs(low_batch_moe.logger, "WARNING") as logs:
                    self.assertIsNone(self._get(moe))
                self.assertIn("layer 3", logs.output[0])
                # Decided once per layer: the second call reads the cached answer.
                self.assertIsNone(moe._low_batch_moe)
                with self.assertNoLogs(low_batch_moe.logger, "WARNING"):
                    self.assertIsNone(self._get(moe))
        for overrides in (
            dict(scoring_func="softmax"),
            dict(renormalize=False),
            dict(use_grouped_topk=True),
            dict(num_shared_topk_slots=1),
            dict(custom_routing_function=lambda *a: None),
            dict(apply_routed_scaling_factor_on_output=False),
        ):
            with self.subTest(overrides=overrides):
                self.assertIsNone(self._get(_moe(**overrides)))
        for columns in (192, 1536):
            with self.subTest(columns=columns):
                self.assertIsNone(self._get(_moe(columns)))
        with envs.FLASHINFER_NVFP4_4OVER6.override(True):
            self.assertIsNone(self._get(_moe()))
        self.runner.assert_not_called()

    def test_servers_that_need_the_stock_routing(self):
        real_recorder = SimpleNamespace()

        def eplb():
            self.exec.moe.enable_eplb = True

        def deterministic():
            self.exec.deterministic.enable_deterministic_inference = True

        def lora():
            self.lora.enable_lora = True

        cases = {
            "EPLB": (eplb, None),
            "deterministic inference": (deterministic, None),
            "LoRA": (lora, None),
            "expert distribution recording": (
                None,
                mock.patch.object(
                    expert_distribution,
                    "get_global_expert_distribution_recorder",
                    return_value=real_recorder,
                ),
            ),
            "expert placement": (
                None,
                mock.patch.object(
                    ExpertLocationDispatchInfo, "init_new", return_value=object()
                ),
            ),
            "routing simulation": (
                None,
                mock.patch(
                    "sglang.srt.layers.moe.topk.routing_simulation_enabled",
                    return_value=True,
                ),
            ),
            "routed-expert capture": (
                None,
                mock.patch(
                    "sglang.srt.state_capturer.routed_experts."
                    "get_global_experts_capturer",
                    return_value=object(),
                ),
            ),
        }
        for reason, (change, patch) in cases.items():
            with self.subTest(reason):
                self._reset()
                moe = _moe()
                if change is not None:
                    change()
                with patch or nullcontext():
                    with self.assertLogs(low_batch_moe.logger, "WARNING") as logs:
                        self.assertIsNone(self._get(moe))
                    self.assertIn(reason, logs.output[0])
                    # Logged once per reason, checked on every call.
                    with self.assertNoLogs(low_batch_moe.logger, "WARNING"):
                        self.assertIsNone(self._get(moe))
                self.runner.assert_not_called()
                # A server condition is not cached on the layer.
                self.assertFalse(hasattr(moe, "_low_batch_moe"))

    def test_capture_of_a_layer_that_does_not_allow_it_is_no_reason(self):
        with mock.patch(
            "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
            return_value=object(),
        ):
            self.assertIsNotNone(
                self._get(_moe(allow_routed_experts_capture=False)),
            )

    def test_first_run_is_logged_once(self):
        moe = _moe()
        low_batch = SimpleNamespace(columns=384)
        with self.assertLogs(low_batch_moe.logger, "INFO") as logs:
            low_batch_moe.log_first_run(moe, low_batch, 16, True)
        self.assertEqual(len(logs.output), 1)
        for part in ("layer=3", "rows=16", "intermediate_columns=384", "capture=True"):
            self.assertIn(part, logs.output[0])
        with self.assertNoLogs(low_batch_moe.logger, "INFO"):
            low_batch_moe.log_first_run(moe, low_batch, 8, False)


class TestLowBatchMoeCacheName(CustomTestCase):
    def test_layer_class_does_not_shadow_the_runner_cache(self):
        # get_low_batch_moe caches the built runner on the layer under
        # "_low_batch_moe"; a class attribute of that name would be read back
        # as an already-built runner.
        self.assertFalse(hasattr(minimax_m3.MiniMaxM3MoE, "_low_batch_moe"))


class TestLowBatchMoeForward(CustomTestCase):
    """MiniMaxM3MoE.forward_normal: where the kernels replace the stock chain."""

    ROWS = 8

    def setUp(self):
        self._reset()
        patch = mock.patch.object(
            low_batch_moe, "get_low_batch_moe", lambda *args: self.get(*args)
        )
        patch.start()
        self.addCleanup(patch.stop)

    def _reset(self):
        low_batch_moe._logged.clear()
        self.x = torch.ones(self.ROWS, 16, dtype=torch.bfloat16)
        self.logits = torch.zeros(self.ROWS, EXPERTS)
        self.triple = (
            torch.zeros(4 * self.ROWS, 16, dtype=torch.bfloat16),
            torch.ones(self.ROWS, TOP_K, dtype=torch.bfloat16),
            torch.zeros(self.ROWS, TOP_K, dtype=torch.int32),
        )
        self.low_batch = SimpleNamespace(
            columns=768, run=mock.Mock(return_value=self.triple)
        )
        self.stock = mock.Mock(
            return_value=flashinfer_trtllm._make_deferred_finalize_output(
                self.triple, top_k=TOP_K
            )
        )
        self.get = mock.Mock(return_value=self.low_batch)
        self.stream = SimpleNamespace(
            wait_stream=lambda s: None, record_event=lambda: object()
        )

    def _moe(self):
        moe = SimpleNamespace(
            layer_id=5,
            alt_stream=self.stream,
            shared_experts=object(),
            router_quant_overlap=True,
            _forward_shared_experts=lambda h: None,
            _compute_router_logits=lambda h: self.logits,
            topk=mock.Mock(return_value="topk"),
            experts=SimpleNamespace(forward_deferred_finalize=self.stock),
        )
        for name in (
            "_forward_router_experts",
            "_get_low_batch_moe",
            "_forward_low_batch_experts",
        ):
            setattr(moe, name, partial(getattr(minimax_m3.MiniMaxM3MoE, name), moe))
        return moe

    def _forward(self, moe, *, switch, defer=True, capture=True, compare=False):
        class _StreamCtx:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        self.pre_quant = mock.Mock(
            return_value=flashinfer_trtllm.Nvfp4PerTokenInputPreQuant(
                torch.zeros(self.ROWS, 8, dtype=torch.uint8),
                torch.zeros(self.ROWS, 1, dtype=torch.uint8),
                torch.ones(self.ROWS),
            )
        )
        with (
            envs.SGLANG_MINIMAX_M3_LOW_BATCH_MOE.override(switch),
            envs.SGLANG_MINIMAX_M3_LOW_BATCH_MOE_COMPARE.override(compare),
            mock.patch.object(
                minimax_m3,
                "get_forward",
                return_value=SimpleNamespace(defer_moe_finalize=defer),
            ),
            mock.patch.object(minimax_m3, "get_is_capture_mode", return_value=capture),
            mock.patch.object(
                minimax_m3, "is_in_breakable_cuda_graph", return_value=False
            ),
            mock.patch.object(
                minimax_m3, "is_in_tc_piecewise_cuda_graph", return_value=False
            ),
            mock.patch.object(torch.cuda, "current_stream", return_value=self.stream),
            mock.patch.object(torch.cuda, "stream", return_value=_StreamCtx()),
            mock.patch.object(
                flashinfer_trtllm, "quantize_nvfp4_per_token_input", self.pre_quant
            ),
            mock.patch.object(low_batch_moe, "log_compare") as self.log_compare,
        ):
            return minimax_m3.MiniMaxM3MoE.forward_normal(moe, self.x)

    def test_switch_off_keeps_the_stock_chain(self):
        moe = self._moe()
        out = self._forward(moe, switch=False)
        self.get.assert_not_called()
        self.low_batch.run.assert_not_called()
        self.pre_quant.assert_called_once()
        self.stock.assert_called_once()
        self.assertIsNotNone(self.stock.call_args.kwargs["pre_quant_input"])
        self.assertIsInstance(out, MoeDeferredFinalize)

    def test_switch_on_runs_the_kernels_instead(self):
        for capture in (True, False):
            with self.subTest(capture=capture):
                self._reset()
                moe = self._moe()
                with self.assertLogs(low_batch_moe.logger, "INFO") as logs:
                    out = self._forward(moe, switch=True, capture=capture)
                self.assertIn("layer=5 rows=8", logs.output[0])
                self.get.assert_called_once_with(moe, self.ROWS)
                self.low_batch.run.assert_called_once()
                x, logits = self.low_batch.run.call_args.args
                self.assertTrue(torch.equal(x, self.x))
                self.assertIs(logits, self.logits)
                # No stock routing, no stock experts, no second input quantization.
                moe.topk.assert_not_called()
                self.stock.assert_not_called()
                self.pre_quant.assert_not_called()
                self.assertIsInstance(out, MoeDeferredFinalize)
                self.assertEqual(out.m, self.ROWS)
                self.assertEqual(
                    out.expert_weights.data_ptr(), self.triple[1].data_ptr()
                )
                self.assertEqual(tuple(out.permuted_indices.shape), (self.ROWS, TOP_K))
                self.assertEqual(
                    out.routed_output.data_ptr(), self.triple[0].data_ptr()
                )

    def test_switch_on_without_a_fit_keeps_the_stock_chain(self):
        self.get.return_value = None
        moe = self._moe()
        out = self._forward(moe, switch=True)
        self.get.assert_called_once_with(moe, self.ROWS)
        self.pre_quant.assert_called_once()
        self.stock.assert_called_once()
        self.assertIsInstance(out, MoeDeferredFinalize)

    def test_only_deferred_finalize_calls_are_considered(self):
        moe = self._moe()
        moe.experts = mock.Mock(return_value=torch.zeros(self.ROWS, 16))
        self._forward(moe, switch=True, defer=False)
        self.get.assert_not_called()
        self.low_batch.run.assert_not_called()
        moe.experts.assert_called_once()

    def test_compare_runs_the_stock_chain_on_eager_calls_only(self):
        moe = self._moe()
        self._forward(moe, switch=True, capture=True, compare=True)
        self.stock.assert_not_called()
        self.log_compare.assert_not_called()
        self._forward(moe, switch=True, capture=False, compare=True)
        self.stock.assert_called_once()
        self.log_compare.assert_called_once()
        self.assertIs(self.log_compare.call_args.args[2], self.triple)


class TestRoutingRecordSizes(CustomTestCase):
    def test_widths_and_tile_counts(self):
        self.assertEqual(
            [_record.width(r) for r in (1, 8, 9, 16, 17, 32)],
            [8] * 2 + [16] * 2 + [32] * 2,
        )
        # Up to 8 rows every selected expert owns one tile.
        self.assertEqual(_record.max_ctas(1, TOP_K, EXPERTS), 4)
        self.assertEqual(_record.max_ctas(8, TOP_K, EXPERTS), 32)
        self.assertEqual(_record.max_ctas(32, TOP_K, EXPERTS), 128)
        # More slots than experts: the rest fill whole 8-row tiles.
        self.assertEqual(_record.max_ctas(64, TOP_K, EXPERTS), 128 + 16)
        self.assertEqual([_record.cta_words(c) for c in (1, 4, 5)], [4, 4, 8])
        self.assertEqual(_record.route_words(4), 4 + 3 * 4 + 8 * 4)


if __name__ == "__main__":
    unittest.main()
