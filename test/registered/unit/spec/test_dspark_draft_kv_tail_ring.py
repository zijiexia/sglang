import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import (
    check_deferred_allocation_state_types,
)
from sglang.srt.disaggregation.utils import draft_kv_ring_row_pairs
from sglang.srt.environ import envs
from sglang.srt.speculative.dflash_draft_ring import (
    draft_kv_ring_paged_rows_per_req,
    draft_kv_ring_pool_rows,
)
from sglang.srt.speculative.dspark_components.dspark_draft_tail_ring import (
    DSparkDraftTailRing,
    DSparkDraftTailSender,
    draft_kv_tail_ring_unsupported_reason,
    draft_tail_floor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 128
WINDOW_LEFT = 4095
BLOCK = 8
REQ_ROWS = 6
MHA_DRAFT = {
    "num_hidden_layers": 5,
    "layer_types": ["sliding_attention"] * 5,
    "sliding_window": 4096,
}


def _pool():
    return SimpleNamespace(page_size=PAGE, maybe_get_custom_mem_pool=lambda: None)


def _ring(context_cap=0) -> DSparkDraftTailRing:
    return DSparkDraftTailRing(
        context_cap=context_cap,
        rows_per_req=draft_kv_ring_paged_rows_per_req(
            window_left=WINDOW_LEFT, block_size=BLOCK, page_size=PAGE
        ),
        dcp_size=1,
        req_to_token_rows=REQ_ROWS,
        device=torch.device("cpu"),
        window_left=WINDOW_LEFT,
        dcp_rank=0,
        pool=_pool(),
        page_size=PAGE,
    )


def _reason(**overrides):
    kwargs = dict(
        draft_backend="trtllm_mha",
        disaggregation_mode="decode",
        disaggregation_transfer_backend="mooncake",
        disaggregation_decode_host_receive_threshold=1.0,
        enable_unified_memory=False,
        attn_tp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        pp_size=1,
        draft_window_size=None,
        is_cuda=True,
    )
    kwargs.update(overrides)
    draft = kwargs.pop("draft", MHA_DRAFT)
    return draft_kv_tail_ring_unsupported_reason(
        lambda: SimpleNamespace(**draft, to_dict=lambda: draft), **kwargs
    )


class TestDSparkDraftKVTailRing(CustomTestCase):
    def test_floor(self):
        self.assertEqual(draft_tail_floor(100, WINDOW_LEFT), 0)
        self.assertEqual(draft_tail_floor(4096, WINDOW_LEFT), 0)
        self.assertEqual(draft_tail_floor(4097, WINDOW_LEFT), 1)
        self.assertEqual(draft_tail_floor(150000, WINDOW_LEFT), 150000 - 4096)
        self.assertEqual(draft_tail_floor(150000, WINDOW_LEFT, 512), 150000 - 512)
        self.assertEqual(draft_tail_floor(300, WINDOW_LEFT, 512), 0)

    def test_decode_rows_are_the_ring_locs_of_the_window(self):
        ring = _ring()
        for req, seq_len in ((0, 5), (2, 4096), (3, 4097), (5, 123457)):
            rows = ring.transfer_rows(req, seq_len)
            floor = draft_tail_floor(seq_len, WINDOW_LEFT)
            self.assertEqual(int(ring.min_pos[req]), floor)
            positions = torch.arange(floor, seq_len)
            want = ring.locs(torch.full_like(positions, req), positions)
            self.assertEqual(rows.dtype, np.int32)
            self.assertTrue(np.array_equal(rows, want.numpy()))
            # Distinct rows inside the request's block, never the sink page.
            self.assertEqual(len(set(rows.tolist())), seq_len - floor)
            base = PAGE + req * ring.rows_per_req
            self.assertTrue(((rows >= base) & (rows < base + ring.rows_per_req)).all())
            # The rows a later draft block writes do not alias a key its window
            # still reads.
            block = torch.arange(seq_len, seq_len + BLOCK)
            block_rows = ring.locs(torch.full_like(block, req), block)
            read_from = seq_len + BLOCK - (WINDOW_LEFT + 1)
            still_read = rows[max(0, read_from - floor) :]
            self.assertFalse(set(block_rows.tolist()) & set(still_read.tolist()))

    def test_window_rows_equal_locs_and_are_shared_within_a_step(self):
        ring = _ring()
        ring.transfer_rows(1, 5000)
        ring.transfer_rows(3, 123457)
        ring.reset_floor(4, 77)
        reqs = torch.tensor([3, 1, 4, 0])
        starts = torch.tensor([123457, 5000, 77, 9])
        for step in range(0, 9000, 1777):
            positions_2d = (starts + step)[:, None] + torch.arange(BLOCK)[None, :]
            rows = ring.window_rows(reqs, positions_2d)
            want = ring.locs(reqs.repeat_interleave(BLOCK), positions_2d.reshape(-1))
            self.assertTrue(torch.equal(rows.reshape(-1), want))
            self.assertIs(ring.window_rows(reqs, positions_2d), rows)
        # A padded batch: more request indices than window rows.
        positions_2d = starts[:2, None] + torch.arange(BLOCK)[None, :]
        self.assertEqual(ring.window_rows(reqs, positions_2d).shape, (2, BLOCK))

    def test_rows_fit_the_pool(self):
        ring = _ring()
        pool_rows = draft_kv_ring_pool_rows(
            req_to_token_rows=REQ_ROWS, rows_per_req=ring.rows_per_req, page_size=PAGE
        )
        rows = ring.transfer_rows(REQ_ROWS - 1, 99999)
        self.assertLess(int(rows.max()), pool_rows)

    def test_prefill_rows_pair_with_decode_rows(self):
        req_to_token = torch.arange(1, 1 + 3 * 200000, dtype=torch.int32).view(3, -1)
        sender = DSparkDraftTailSender(pool=_pool(), window_left=WINDOW_LEFT)
        ring = _ring()
        for seq_len in (7, 4096, 150001):
            src = sender.target_rows(req_to_token, 1, seq_len).numpy()
            dst = ring.transfer_rows(4, seq_len)
            floor = draft_tail_floor(seq_len, WINDOW_LEFT)
            self.assertTrue(np.array_equal(src, req_to_token[1, floor:seq_len].numpy()))
            a, b = draft_kv_ring_row_pairs(src, dst)
            self.assertEqual(len(a), seq_len - floor)
            self.assertEqual(len(b), seq_len - floor)

    def test_context_cap(self):
        ring = _ring(context_cap=512)
        rows = ring.transfer_rows(1, 10000)
        self.assertEqual(len(rows), 512)
        self.assertEqual(int(ring.min_pos[1]), 10000 - 512)
        self.assertEqual(
            int(ring.relative_seq_lens(torch.tensor([1]), torch.tensor([10000]))), 512
        )

    def test_sender_registers_one_item_per_token_row(self):
        pool = _pool()
        pool.get_contiguous_buf_infos = lambda: (
            [10, 20],
            [1 << 20, 1 << 20],
            [PAGE * 512] * 2,
        )
        sender = DSparkDraftTailSender(pool=pool, window_left=WINDOW_LEFT)
        self.assertEqual(
            sender.ring_buf_infos(), ([10, 20], [1 << 20, 1 << 20], [512, 512])
        )
        self.assertEqual(sender.floor_buf_infos(), ([], [], []))
        self.assertTrue(sender.paged)

    def test_unsupported_reasons(self):
        self.assertIsNone(_reason())
        self.assertIsNone(_reason(disaggregation_mode="prefill"))
        self.assertIn("PD", _reason(disaggregation_mode="null"))
        self.assertIn("nixl", _reason(disaggregation_transfer_backend="nixl"))
        self.assertIn("trtllm_mha", _reason(draft_backend="fa4"))
        self.assertIn("attention TP 1", _reason(attn_tp_size=2))
        self.assertIn("attention TP 1", _reason(dcp_size=2))
        self.assertIn("unified", _reason(enable_unified_memory=True))
        self.assertIn(
            "sliding_attention",
            _reason(draft={**MHA_DRAFT, "layer_types": ["full_attention"] * 5}),
        )

    def test_deferred_allocation_accepts_the_ring_only_with_the_switch(self):
        states = [
            StateType.MINIMAX_INDEX_K,
            StateType.DRAFT_RING,
            StateType.REQUEST_ROW,
        ]
        with envs.SGLANG_DSPARK_DRAFT_KV_TAIL_RING.override(False):
            with self.assertRaises(ValueError):
                check_deferred_allocation_state_types(states)
        with envs.SGLANG_DSPARK_DRAFT_KV_TAIL_RING.override(True):
            check_deferred_allocation_state_types(states)


if __name__ == "__main__":
    unittest.main()
