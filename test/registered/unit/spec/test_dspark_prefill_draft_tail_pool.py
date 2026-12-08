import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.mem_cache.unified_cache.draft_store_tail import DraftStoreTail
from sglang.srt.speculative.dspark_components.dspark_draft_tail_ring import (
    DSparkDraftTailSender,
)
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_prefill_draft_pages import (
    DEFAULT_PENDING_REQUESTS,
    PrefillDraftTailPages,
    prefill_draft_tail_pool_pages,
    tail_pages_per_request,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 4
WINDOW = 8  # a request pins at most 3 pages: (8 + 3) // 4 rounded up


def _pages(draft_pages=12, request_rows=2, target_pages=64) -> PrefillDraftTailPages:
    return PrefillDraftTailPages(
        draft_pages=draft_pages,
        target_pages=target_pages,
        page_size=PAGE,
        window=WINDOW,
        request_rows=request_rows,
    )


class TestPoolSize(CustomTestCase):
    def test_pages_per_request_cover_an_unaligned_window(self):
        assert tail_pages_per_request(4096, 128) == 33
        assert tail_pages_per_request(WINDOW, PAGE) == 3

    def test_default_size_serves_every_request_row_and_pending_loads(self):
        pages = prefill_draft_tail_pool_pages(
            window=4096, page_size=128, request_rows=64
        )
        assert pages == 33 * (64 + DEFAULT_PENDING_REQUESTS)

    def test_configured_size_must_serve_every_request_row(self):
        assert (
            prefill_draft_tail_pool_pages(
                window=4096, page_size=128, request_rows=64, configured=4000
            )
            == 4000
        )
        with self.assertRaises(ValueError):
            prefill_draft_tail_pool_pages(
                window=4096, page_size=128, request_rows=64, configured=2000
            )
        # -n: the request rows' pages and n loads.
        assert (
            prefill_draft_tail_pool_pages(
                window=4096, page_size=128, request_rows=64, configured=-2
            )
            == 33 * 66
        )

    def test_a_pool_without_room_for_one_load_is_refused(self):
        with self.assertRaises(ValueError):
            _pages(draft_pages=7, request_rows=2)


class TestPageTable(CustomTestCase):
    def test_tail_pages_are_mapped_and_the_rest_is_not(self):
        pages = _pages()
        # A request of 22 tokens: its window starts at page (22 - 8) // 4 = 3.
        assert pages.first_page(22) == 3
        placed = pages.place("a", [10, 11, 12, 13, 14, 15], 3, admitted=True)
        assert placed == 3
        assert [pages.mapped(p) for p in (10, 11, 12, 13, 14, 15)] == [
            False,
            False,
            False,
            True,
            True,
            True,
        ]
        assert pages.first_unmapped([13, 14, 15]) is None
        assert pages.first_unmapped([12, 13]) == 0
        # Rows: the page's draft page for a mapped slot, the sink page for others.
        slots = torch.tensor([13 * PAGE + 1, 10 * PAGE + 2, 15 * PAGE + 3])
        draft = pages.draft_pages(np.array([13, 10, 15]))
        assert draft[1] == 0 and draft[0] != draft[2] and 0 not in (draft[0], draft[2])
        expected = [draft[0] * PAGE + 1, 2, draft[2] * PAGE + 3]
        assert pages.rows(slots).tolist() == expected
        assert pages.map_indices(slots).tolist() == expected

    def test_a_slot_filled_again_below_a_window_loses_its_draft_page(self):
        pages = _pages()
        pages.place("a", [5], 0, admitted=True)
        pages.release("a")
        assert pages.mapped(5)
        # The slot went back to the allocator and another request computes a
        # page below its own window into it.
        pages.place("b", [5, 6], 1, admitted=True)
        assert not pages.mapped(5) and pages.mapped(6)
        assert pages.rows(torch.tensor([5 * PAGE])).item() == 0

    def test_unpinned_tails_stay_until_the_pool_needs_the_page(self):
        pages = _pages(draft_pages=9, request_rows=2)  # 3 pages for loads
        pages.place("a", [1, 2, 3], 0, admitted=True)
        pages.place("b", [4, 5, 6], 0, admitted=True)
        pages.release("a")  # a's transfer is over: its tail is a cached prefix
        assert pages.first_unmapped([1, 2, 3]) is None
        pages.place("c", [7, 8, 9], 0, admitted=True)
        assert pages.first_unmapped([1, 2, 3]) is None  # free pages went first
        pages.release("c")
        # d needs three pages: the least recently used unpinned ones go, never
        # b's, which is still being transferred.
        pages.place("d", [20, 21, 22], 0, admitted=True)
        assert [pages.mapped(p) for p in (1, 2, 3)] == [False] * 3
        assert pages.first_unmapped([4, 5, 6, 7, 8, 9, 20, 21, 22]) is None
        assert pages.stats["reused_pages"] == 3
        pages.place("e", [30, 31, 32], 0, admitted=True)
        assert pages.first_unmapped([4, 5, 6]) is None
        assert [pages.mapped(p) for p in (7, 8, 9)] == [False] * 3

    def test_a_hit_refreshes_a_cached_tail(self):
        pages = _pages(draft_pages=9, request_rows=2)
        pages.place("a", [1, 2, 3], 0, admitted=True)
        pages.place("b", [4, 5, 6], 0, admitted=True)
        pages.place("c", [7, 8, 9], 0, admitted=True)
        for owner in "abc":
            pages.release(owner)
        assert pages.pin("h", [1, 2, 3], admitted=True)  # a later turn hits a
        pages.release("h")
        pages.place("d", [20, 21, 22], 0, admitted=True)
        assert pages.first_unmapped([1, 2, 3]) is None
        assert [pages.mapped(p) for p in (4, 5, 6)] == [False] * 3

    def test_pin_refuses_a_window_with_a_page_without_draft(self):
        pages = _pages()
        pages.place("a", [1, 2], 0, admitted=True)
        assert not pages.pin("h", [1, 2, 3], admitted=True)
        assert pages.held("h") == []

    def test_loads_stay_inside_their_budget_and_requests_always_fit(self):
        pages = _pages(draft_pages=9, request_rows=2)  # budget for loads: 3
        assert pages.pending_budget == 3
        assert pages.place(("load", "x"), [1, 2, 3], 0, admitted=False) == 3
        # A second load does not fit while the first is not adopted.
        assert pages.place(("load", "y"), [4, 5], 0, admitted=False) == 0
        assert pages.stats["pending_unplaced_pages"] == 2
        assert not pages.mapped(4)
        # Two admitted requests take their three pages each whatever loads hold.
        assert pages.place("a", [10, 11, 12], 0, admitted=True) == 3
        assert pages.place("b", [13, 14, 15], 0, admitted=True) == 3
        assert pages.stats["admitted_unplaced_pages"] == 0
        # The load is adopted: its request pins the pages, the load lets go.
        assert pages.pin("x", pages.held(("load", "x")), admitted=True)
        pages.release(("load", "x"))
        assert pages.state()["pending_pins"] == 0
        pages.release("a")
        assert pages.place(("load", "y"), [4, 5], 0, admitted=False) == 2

    def test_a_store_write_keeps_its_pages_after_the_request_left(self):
        pages = _pages(draft_pages=9, request_rows=2)
        pages.place("a", [1, 2, 3], 0, admitted=True)
        write = object()
        assert pages.pin(write, [2, 3], forced=True)
        pages.release("a")
        pages.place("b", [4, 5, 6], 0, admitted=True)
        pages.place("c", [7, 8, 9], 0, admitted=True)
        pages.place("d", [10], 0, admitted=True)  # takes the only unpinned page
        assert not pages.mapped(1) and pages.mapped(2) and pages.mapped(3)
        pages.release(write)
        assert pages.state()["pinned"] == 7 and pages.state()["pending_pins"] == 0

    def test_rebind_moves_the_draft_page_to_the_page_the_tree_kept(self):
        pages = _pages()
        pages.place("a", [1, 2], 0, admitted=True)
        draft = pages.draft_pages(np.array([1, 2])).tolist()
        # The tree already held the same tokens at pages 8 (no draft KV) and 9.
        pages.place("other", [9], 0, admitted=True)
        pages.rebind("a", 1, 8)
        pages.rebind("a", 2, 9)
        assert not pages.mapped(1) and not pages.mapped(2)
        assert pages.draft_pages(np.array([8])).tolist() == [draft[0]]
        assert pages.held("a") == [8, 9]
        assert pages.stats["rebound_pages"] == 1
        pages.release("a")
        pages.release("other")
        assert pages.state()["pinned"] == 0

    def test_release_is_idempotent_and_counts_go_back(self):
        pages = _pages()
        pages.place(("load", "x"), [1, 2], 0, admitted=False)
        pages.place("a", [2, 3], 0, admitted=True)
        pages.release(("load", "x"))
        pages.release(("load", "x"))
        assert pages.state()["pinned"] == 2 and pages.state()["pending_pins"] == 0
        pages.release("a")
        state = pages.state()
        assert (state["pinned"], state["owners"], state["mapped"]) == (0, 0, 3)


class TestStoreTailWithPool(CustomTestCase):
    def test_validity_is_the_page_table(self):
        pages = _pages()
        tail = DraftStoreTail(WINDOW, PAGE, pages=pages)
        assert tail.has_missing()
        assert tail.mark_loaded([1, 2, 3, 4], 2, owner=("load", "x"))
        assert [tail.is_missing(p) for p in (1, 2, 3, 4)] == [True, True, False, False]
        assert tail.first_missing([3, 4]) is None and tail.first_missing([2, 3]) == 0
        # Computed pages are placed by the prefill forward, not by the insert.
        tail.mark_computed([1, 2])
        assert tail.is_missing(1)
        assert tail.stats["loaded_draft_pages"] == 2

    def test_a_load_without_draft_pages_is_refused_and_holds_nothing(self):
        pages = _pages(draft_pages=9, request_rows=2)
        tail = DraftStoreTail(WINDOW, PAGE, pages=pages)
        assert tail.mark_loaded([1, 2, 3], 0, owner=("load", "x"))
        assert not tail.mark_loaded([4, 5, 6], 1, owner=("load", "y"))
        assert pages.held(("load", "y")) == []
        assert tail.stats["loaded_pages"] == 3


class TestSender(CustomTestCase):
    def test_the_last_window_is_sent_from_its_draft_pages(self):
        pages = _pages()
        req_to_token = torch.zeros((2, 40), dtype=torch.int32)
        # 22 tokens at KV pages 10..15 (the last one partial).
        req_to_token[1, :24] = torch.arange(10 * PAGE, 16 * PAGE)
        pages.place("a", [10, 11, 12, 13, 14, 15], pages.first_page(22), admitted=True)
        sender = DSparkDraftTailSender(
            pool=SimpleNamespace(page_size=PAGE),
            window_left=WINDOW - 1,
            tail_pages=pages,
        )
        rows = sender.target_rows(req_to_token, 1, 22)
        assert rows.dtype == torch.int32
        assert rows.tolist() == pages.draft_pages(np.array([13, 14, 15])).tolist()
        assert pages.stats["sent_pages"] == 3
        assert pages.stats["sent_pages_without_draft"] == 0

    def test_without_the_pool_the_target_pages_are_sent(self):
        req_to_token = torch.arange(10 * PAGE, 16 * PAGE, dtype=torch.int32)[None]
        sender = DSparkDraftTailSender(
            pool=SimpleNamespace(page_size=PAGE), window_left=WINDOW - 1
        )
        assert sender.target_rows(req_to_token, 0, 22).tolist() == [13, 14, 15]


class TestPrefillPlacement(CustomTestCase):
    def _injector(self, pages, req_to_token):
        injector = TargetHiddenKvInjector.__new__(TargetHiddenKvInjector)
        injector.draft_tail_pages = pages
        injector.model_runner = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token)
        )
        return injector

    def _req(self, name, prompt_len):
        return SimpleNamespace(
            cache_request_handle=name, full_untruncated_fill_ids=[0] * prompt_len
        )

    def test_a_chunk_places_only_the_pages_of_the_last_window(self):
        pages = _pages()
        req_to_token = torch.zeros((2, 64), dtype=torch.int32)
        injector = self._injector(pages, req_to_token)
        # Request a: 22 tokens from scratch at KV pages 10..15; window from
        # page 3. Request b: 6 tokens after a 16-token device prefix, at
        # pages 30, 31; window from page (22 - 8) // 4 = 3, prefix pages 20..23.
        req_to_token[1, :16] = torch.arange(20 * PAGE, 24 * PAGE)
        pages.place("earlier", [23], 0, admitted=True)  # the prefix's last page
        pages.release("earlier")
        batch = SimpleNamespace(
            reqs=[self._req("a", 22), self._req("b", 22)],
            prefix_lens=[0, 16],
            extend_lens=[22, 6],
            req_pool_indices=torch.tensor([0, 1]),
        )
        cache_loc = torch.cat(
            [
                torch.arange(10 * PAGE, 10 * PAGE + 22),
                torch.arange(30 * PAGE, 30 * PAGE + 6),
            ]
        )
        rows = injector._place_tail_pages(batch, cache_loc)
        assert [pages.mapped(p) for p in range(10, 16)] == [False] * 3 + [True] * 3
        assert pages.mapped(30) and pages.mapped(31)
        assert pages.held("a") == [13, 14, 15]
        # b came in without the linker's gate: its prefix page is held as well.
        assert pages.held("b") == [23, 30, 31]
        draft = pages.draft_pages(np.array([13, 30]))
        assert rows[:12].tolist() == list(range(12))[:PAGE] * 3  # the sink page
        assert rows[12].item() == draft[0] * PAGE
        assert rows[22].item() == draft[1] * PAGE
        assert pages.stats["ungated_prefix_without_draft"] == 0

    def test_a_later_chunk_continues_inside_a_page(self):
        pages = _pages()
        injector = self._injector(pages, torch.zeros((1, 64), dtype=torch.int32))
        req = self._req("a", 22)
        pages.admit("a")
        for prefix, count in ((0, 14), (14, 8)):
            batch = SimpleNamespace(
                reqs=[req],
                prefix_lens=[prefix],
                extend_lens=[count],
                req_pool_indices=torch.tensor([0]),
            )
            injector._place_tail_pages(
                batch, torch.arange(10 * PAGE + prefix, 10 * PAGE + prefix + count)
            )
        assert pages.held("a") == [13, 14, 15]
        assert not pages.mapped(12)

    def test_write_ids_must_match_the_batch(self):
        pages = _pages()
        injector = self._injector(pages, torch.zeros((1, 8), dtype=torch.int32))
        batch = SimpleNamespace(
            reqs=[self._req("a", 5)],
            prefix_lens=[0],
            extend_lens=[5],
            req_pool_indices=torch.tensor([0]),
        )
        with self.assertRaises(RuntimeError):
            injector._place_tail_pages(batch, torch.arange(4))


if __name__ == "__main__":
    unittest.main()
