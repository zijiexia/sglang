"""Linker load_mode "owned": request-owned read-back before admission.

Real cache, allocator, linker wrapper, ``Req`` and ``PrefillAdder``; only the
transport is a stand-in whose reads complete when the test says so. The
scheduler's own hooks (`_prefetch_kvcache`, `_admit_owned_loads`) run as they
are; its admission loop is mirrored by `_admission_pass`.
"""

import ctypes
import random
import threading
import time
from array import array
from concurrent.futures import Future
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import test_unified_cache_linker as linker_tests
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.draft_store_tail import DraftStoreTail
from sglang.srt.mem_cache.unified_cache.linker_config import parse_linker_load_options
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.dspark_components.dspark_prefill_draft_pages import (
    PrefillDraftTailPages,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache import fixtures as shared_cache_suite
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

PAGE = 2
KV = 64
# Prompt lengths: every page but the last partial one is in the store.
SMALL = 7  # 3 stored pages: store part 6, tail 1 + 1 + 2 pages = 6
BIG = 21  # 10 stored pages: store part 20, tail 6


class _BatchBuilt(Exception):
    pass


class TestLinkerOwnedLoad(CustomTestCase):
    def _fixture(self, *, swa=False, metrics=None, async_lookup=False, **env):
        cfg = CacheConfig(
            page_size=PAGE,
            components=(ComponentType.FULL,) + ((ComponentType.SWA,) if swa else ()),
            sliding_window_size=2 if swa else None,
            kv_size=KV,
            num_layers=2,
            full_attention_layer_ids=(0,),
        )
        with patch.object(shared_cache_suite, "get_device", return_value="cpu"):
            cache, allocator, req_pool = build_fixture(cfg, tree_core_backend="python")
        cache.metrics_collector = metrics
        backend = linker_tests._FakeLinker()
        if swa:
            backend.pools[PoolName.SWA] = object()
        backend.load_mode = "owned"
        backend.futures = []
        backend.lookup_futures = []
        if async_lookup:
            backend.prefetch_async_lookup = True

            def submit_lookup(rid, transfers):
                future = Future()
                future.pages = len(transfers[0].keys)
                backend.lookup_futures.append(future)
                return future

            backend.submit_lookup = MagicMock(side_effect=submit_lookup)

        def submit(transfers):
            future = Future()
            backend.futures.append(future)
            return future

        backend.prefetch = MagicMock(side_effect=submit)
        # Every page asked for is in the store.
        backend.lookup = MagicMock(
            side_effect=lambda rid, transfers: list(
                range(1, len(transfers[0].keys) + 1)
            )
        )
        overrides = {"SGLANG_LINKER_OWNED_MAX_LOADING": 0, **env}
        for name, value in overrides.items():
            override = getattr(envs, name).override(value)
            override.__enter__()
            self.addCleanup(override.__exit__, None, None, None)
        with get_context().override_server_args(
            unified_cache_external_linker_config={"load_mode": "owned"}
        ):
            cache.init_cache_linker(backend)
        self.addCleanup(cache.linker.close)
        self.addCleanup(
            lambda: [f.set_result(False) for f in backend.futures if not f.done()]
        )
        self.req_pool = req_pool
        self._offloads_done = 0
        return cache, backend, allocator

    def _request(self, rid, tokens=SMALL, start=1, attempt=0):
        req = Req(
            rid=rid,
            origin_input_text=None,
            origin_input_ids=array("q", range(start, start + tokens)),
            sampling_params=SamplingParams(max_new_tokens=1),
        )
        req.cache_request_handle = CacheRequestHandle(rid, attempt)
        return req

    def _scheduler(self, cache, waiting=(), bootstrap=None, chunked=None):
        return SimpleNamespace(
            enable_unified_cache_external_linker=True,
            enable_hicache_storage=False,
            enable_lmcache=False,
            tree_cache=cache,
            waiting_queue=list(waiting),
            disaggregation_mode=(
                DisaggregationMode.NULL
                if bootstrap is None
                else DisaggregationMode.PREFILL
            ),
            disagg_prefill_bootstrap_queue=SimpleNamespace(queue=list(bootstrap or ())),
            chunked_req=chunked,
            _owned_loads=lambda: cache.linker.owned,
        )

    def _enqueue(self, cache, *reqs):
        for req in reqs:
            Scheduler._prefetch_kvcache(self._scheduler(cache), req)

    def _load_admission(self, cache, reqs, **kwargs):
        cache.check_hicache_events()
        Scheduler._admit_owned_loads(self._scheduler(cache, reqs, **kwargs))

    def _adder(self, cache, allocator, chunk=None):
        return PrefillAdder(
            page_size=PAGE,
            tree_cache=cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=None,
            new_token_ratio=1.0,
            rem_input_tokens=1000,
            rem_chunk_tokens=chunk,
        )

    def _admission_pass(self, cache, allocator, queue, chunk=None):
        """The owned-mode steps of Scheduler._get_new_batch_prefill_raw."""
        owned = cache.linker.owned
        adder = self._adder(cache, allocator, chunk)
        adder.memory_budget.total_offset += owned.ledger_tokens()
        skips = 0
        results = {}
        for req in owned.ready_first(queue):
            if not cache.check_prefetch_progress(req.cache_request_handle):
                continue
            req.init_next_round_input(cache)
            if not owned.plain_prefix_kept(req):
                continue
            if not owned.draft_tail_gate(req):
                continue
            tail = owned.adopt(req)
            if tail is not None:
                adder.memory_budget.total_offset -= tail
            res = adder.add_one_req(req, False, None)
            results[req.rid] = res
            if adder.can_run_list and req is adder.can_run_list[-1]:
                owned.commit(req)
            else:
                if tail is not None:
                    owned.unadopt(req)
                    adder.memory_budget.total_offset += tail
                if skips < owned.scan and adder.budget_state() == AddReqResult.CONTINUE:
                    skips += 1
                    continue
            if res != AddReqResult.CONTINUE:
                break
        return adder, results

    def _scheduler_pass(self, cache, allocator, waiting, chunk=16):
        """Run Scheduler._process_hicache_events and _get_new_batch_prefill_raw
        as they are, over real requests, the real cache and the real
        PrefillAdder, up to the point where the batch would be built. Returns
        the requests the pass admitted."""
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(list(waiting), s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        s.min_free_slots_delayer = None
        s.invariant_checker = Mock()
        s.policy = Mock(
            _bounded_active=False,
            calc_priority=lambda queue, *args, **kwargs: list(queue),
            admission_candidates=lambda queue: iter(queue),
        )
        s.policy.shortest_prefill_chunk_limit.return_value = None
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = chunk
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: PrefillAdder
        s.request_retirer = None
        s.page_size = cache.page_size
        s.tree_cache = cache
        s.token_to_kv_pool_allocator = allocator
        s.new_token_ratio_tracker = SimpleNamespace(current=0.0)
        s.max_prefill_tokens = 1 << 20
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = 16
        s.dllm_config = None
        s.enable_lora = False
        s.disaggregation_mode = DisaggregationMode.NULL
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = []
        s.enable_hicache_storage = False
        s.enable_hierarchical_cache = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = True
        s.truncation_align_size = None
        s.model_config = None
        s.enable_overlap = False
        s.spec_algorithm = None
        s.req_to_token_pool = SimpleNamespace(available_size=lambda: 16)
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        s._drop_unadmitted_match = lambda req: None
        s._maybe_log_schedule_decision = lambda **kwargs: None

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        Scheduler._process_hicache_events(s)
        with (
            get_context().override_server_args(pp_max_micro_batch_size=16),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            try:
                batch, _ = s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None,
                    running_batch=ScheduleBatch(reqs=[]),
                )
            except _BatchBuilt as built:
                return built.args[0]
        assert batch is None
        return []

    def _run_and_publish(self, cache, req):
        """What the batch does with an admitted request: build its prefix row,
        run, release the load references, insert prefix + loaded span."""
        acquire_rows(self.req_pool, self.req_pool.state, [req])
        prefix = cache.prefix_device_indices(req)
        self.req_pool.write((req.kv.req_pool_idx, slice(0, len(prefix))), prefix)
        tokens = req.origin_input_ids[: len(prefix)]
        req.origin_input_ids, req.output_ids = array("q", tokens), array("q")
        req.full_untruncated_fill_ids = array("q", tokens)
        req.extend_end = len(prefix)
        req.kv.kv_committed_len = req.kv.kv_allocated_len = len(prefix)
        req.extra_key = None
        assert cache.finish_external_linker_loads([req]) == []
        cache.checkpoint(req, up_to=req.extend_end)
        cache.unlock(req.lock)
        req.lock = None
        return prefix

    def _free(self, allocator):
        return getattr(allocator, "full_attn_allocator", allocator).available_size()

    def _assert_balanced(self, cache, allocator, held=0):
        assert (
            self._free(allocator)
            + cache.full_evictable_size()
            + cache.full_protected_size()
            + held
            == KV
        )

    def _device_prefix(self, cache, req, tokens=None):
        key = req.origin_input_ids if tokens is None else req.origin_input_ids[:tokens]
        return cache.match_prefix(
            MatchPrefixParams(key=RadixKey(key))
        ).device_prefix_len

    def _publish_prefix(self, cache, backend, allocator, req, *lengths):
        """Other requests computed and inserted the head of ``req``'s prompt,
        one tree node per length; their store writes have completed."""
        for tokens in lengths:
            key = RadixKey(req.origin_input_ids[:tokens])
            match = cache.match_prefix(MatchPrefixParams(key=key))
            have = match.device_prefix_len
            full = getattr(allocator, "full_attn_allocator", allocator)
            value = torch.cat(
                [
                    cache.path_device_indices(match.last_device_node),
                    full.alloc(tokens - have),
                ]
            )
            evicted = {}
            if ComponentType.SWA in cache.components:
                window = allocator.swa_attn_allocator.alloc(2)
                cache.kv_storage().bind_window(
                    cache.window_sub_pool_of_slot(ComponentType.SWA), value[-2:], window
                )
                evicted[ComponentType.SWA] = tokens - 2
            cache.insert(
                InsertParams(
                    key=key,
                    value=value,
                    prev_prefix_len=have,
                    component_evicted_seqlens=evicted,
                )
            )
            backend.completed_offloads.extend(
                [True] * (len(backend.queued_offloads) - self._offloads_done)
            )
            self._offloads_done = len(backend.queued_offloads)
            cache.check_hicache_events()

    # ---- the property ----

    def test_loaded_kv_is_request_owned_until_its_forward(self):
        metrics = linker_tests._RecordingRadixCacheMetrics()
        cache, backend, allocator = self._fixture(metrics=metrics)
        owned = cache.linker.owned
        req = self._request("a")
        handle = req.cache_request_handle
        self._enqueue(cache, req)
        assert cache.staged_storage_prefix_end(handle) == 0
        # Nothing is read or taken at arrival.
        assert not backend.prefetch.called and self._free(allocator) == KV
        assert not cache.check_prefetch_progress(handle)

        self._load_admission(cache, [req])
        (transfers,) = backend.prefetch.call_args.args
        slots = transfers[0].device_indices
        assert len(slots) == 6 and self._free(allocator) == KV - 6
        assert owned.ledger_tokens() == 6 and owned.num_loading() == 1
        assert cache.linker.reads_in_flight()
        # Not in the tree, not admissible, counted as protected.
        assert self._device_prefix(cache, req) == 0
        assert not cache.check_prefetch_progress(handle)
        assert cache.full_protected_size() == 6
        self._assert_balanced(cache, allocator)

        backend.futures[0].set_result(True)
        cache.check_hicache_events()
        assert owned.is_ready(handle) and cache.check_prefetch_progress(handle)
        # Policies that rank by remaining work see the load as cached prefix.
        assert cache.staged_storage_prefix_end(handle) == 6
        # Landed KV is still outside the tree: eviction cannot reach it.
        cache.evict(EvictParams(num_tokens=KV))
        assert self._free(allocator) == KV - 6
        assert self._device_prefix(cache, req) == 0
        assert owned.ledger_tokens() == 6

        adder, results = self._admission_pass(cache, allocator, [req])
        assert adder.can_run_list == [req]
        assert req.prefix_len == 6 and req.kv.cache_protected_len == 0
        assert (req.storage_hit_length, req.storage_hit_start) == (6, 0)
        assert torch.equal(cache.prefix_device_indices(req), slots)
        assert adder.log_input_tokens == 1 and adder.log_storage_hit_tokens == 6
        # The request owns the slots now; the load and its reservation are gone.
        assert not owned.loads and owned.ledger_tokens() == 0
        assert cache.full_protected_size() == 0

        self._run_and_publish(cache, req)
        assert not cache.linker.private_load_indices
        assert self._device_prefix(cache, req) == 6
        match = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self._request("a").origin_input_ids))
        )
        assert torch.equal(cache.path_device_indices(match.last_device_node), slots)
        self._assert_balanced(cache, allocator)
        assert owned.counters["loaded_tokens"] == owned.counters["adopted_tokens"] == 6
        assert owned.counters["lost_tokens"] == 0
        assert metrics.value(metrics.linker_load_tokens, mode="owned") == 6
        assert not cache.linker.reads_in_flight()
        cache.sanity_check()

    def test_swa_window_slots_follow_the_loaded_span(self):
        cache, backend, allocator = self._fixture(swa=True)
        req = self._request("a")
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        by_pool = {t.name: t for t in backend.prefetch.call_args.args[0]}
        assert len(by_pool[PoolName.SWA].device_indices) == 2
        assert allocator.swa_attn_allocator.available_size() == KV - 2
        backend.futures[0].set_result(True)
        cache.check_hicache_events()
        req.init_next_round_input(cache)
        assert cache.linker.owned.adopt(req) == 6
        full = by_pool[PoolName.KV].device_indices
        assert torch.equal(
            allocator.translate_loc_from_full_to_swa(full[-2:]),
            by_pool[PoolName.SWA].device_indices,
        )
        window = cache.window_sub_pool_of_slot(ComponentType.SWA)
        assert req.kv.get_evicted_seqlen(window) == 4
        cache.linker.owned.unadopt(req)
        cache.linker.release_request(req.cache_request_handle)
        assert allocator.swa_attn_allocator.available_size() == KV
        assert allocator.full_attn_allocator.available_size() == KV

    # ---- the gate ----

    def test_gate_reserves_tails_and_scans_past_a_refused_request(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        a, b, c = (self._request(r, BIG, start=100 * i) for i, r in enumerate("abc", 1))
        d = self._request("d", SMALL, start=400)
        self._enqueue(cache, a, b, c, d)
        self._load_admission(cache, [d, c, b, a])  # queue order is not arrival order
        # a: 26 of 64. b: 26 of 44 - 6. c: 26 > 24 - 12, refused. d: 12 fits.
        assert [h.rid for h in owned.loads] == ["a", "b", "d"]
        assert owned.waiting[c.cache_request_handle][0] == "gate"
        assert owned.ledger_tokens() == 18 and self._free(allocator) == KV - 46
        assert owned.counters["gate_refused_requests"] == 1
        assert owned.counters["loads_admitted"] == 3
        # The refused request is looked up once, not on every pass.
        lookups = backend.lookup.call_count
        self._load_admission(cache, [a, b, c, d])
        assert backend.lookup.call_count == lookups == 4
        assert owned.counters["gate_refusals"] == 2
        # Room comes back only when a holder has run, never by taking from one.
        for future in backend.futures:
            future.set_result(True)
        cache.check_hicache_events()
        adder, _ = self._admission_pass(cache, allocator, [c, d, b, a])
        assert [r.rid for r in adder.can_run_list] == ["a", "b", "d"]
        for req in (a, b, d):
            cache.unlock(req.lock)
            cache.linker.private_load_indices.pop(req.rid)
        assert owned.ledger_tokens() == 0 and not owned.loads

    def test_gate_counts_what_the_chunked_request_still_needs(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        req = self._request("a")
        self._enqueue(cache, req)
        chunked = SimpleNamespace(
            full_untruncated_fill_ids=array("q", range(KV - 11 + 10)), prefix_len=10
        )
        # 64 free - 53 the chunked request still allocates = 11 < 12.
        self._load_admission(cache, [req], chunked=chunked)
        assert not owned.loads and owned.waiting[req.cache_request_handle][0] == "gate"
        chunked.prefix_len = 11
        self._load_admission(cache, [req], chunked=chunked)
        assert list(owned.loads) == [req.cache_request_handle]

    def test_scan_stops_after_the_configured_refusals_and_load_cap_holds(self):
        cache, backend, allocator = self._fixture(SGLANG_LINKER_OWNED_SCAN=1)
        owned = cache.linker.owned
        held = allocator.alloc(KV - 20)
        big = self._request("big", BIG)
        small = self._request("small", SMALL, start=400)
        self._enqueue(cache, big, small)
        self._load_admission(cache, [big, small])
        assert not owned.loads
        assert owned.waiting[big.cache_request_handle][0] == "gate"
        assert owned.waiting[small.cache_request_handle][0] == "scan_closed"
        assert owned.waiting_reason([big, small]) == "load_gate"
        allocator.free(held)

        cache, backend, allocator = self._fixture(SGLANG_LINKER_OWNED_MAX_LOADING=1)
        owned = cache.linker.owned
        a, b = self._request("a"), self._request("b", start=400)
        self._enqueue(cache, a, b)
        self._load_admission(cache, [a, b])
        assert [h.rid for h in owned.loads] == ["a"]
        assert owned.waiting[b.cache_request_handle] == ("load_cap", None)
        assert owned.waiting_reason([a, b]) == "loading"
        assert owned.waiting_reason([b]) == "load_cap"
        backend.futures[0].set_result(True)
        self._load_admission(cache, [a, b])
        # A landed load does not count against the cap.
        assert [h.rid for h in owned.loads] == ["a", "b"]

    def test_request_that_never_fits_computes(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        giant = self._request("giant", KV + 3)
        self._enqueue(cache, giant)
        self._load_admission(cache, [giant])
        assert not owned.loads and not backend.prefetch.called
        assert owned.counters["plain_oversize"] == 1
        assert cache.check_prefetch_progress(giant.cache_request_handle)

    def test_gate_wait_timeout_falls_back_to_compute(self):
        cache, backend, allocator = self._fixture(SGLANG_LINKER_OWNED_GATE_WAIT_S=0.0)
        owned = cache.linker.owned
        held = allocator.alloc(KV - 10)
        req = self._request("a")
        handle = req.cache_request_handle
        self._enqueue(cache, req)
        ops = []
        cache._all_reduce_attn_groups = lambda value, op: ops.append(op)
        self._load_admission(cache, [req])
        assert owned.waiting[handle][0] == "gate"
        assert not cache.check_prefetch_progress(handle)
        self._load_admission(cache, [req])
        # The clock is agreed across ranks before anyone acts on it.
        assert torch.distributed.ReduceOp.MAX in ops
        assert owned.counters["plain_gate_timeout"] == 1
        assert cache.check_prefetch_progress(handle) and not backend.prefetch.called
        allocator.free(held)

    def test_drain_stops_later_loads_until_the_refused_request_fits(self):
        cache, backend, allocator = self._fixture(
            SGLANG_LINKER_OWNED_DRAIN_AFTER_S=0.0, SGLANG_LINKER_OWNED_GATE_WAIT_S=1e9
        )
        owned = cache.linker.owned
        held = allocator.alloc(KV - 20)
        big = self._request("big", BIG, start=100)
        early = self._request("early", start=400)
        late = self._request("late", start=500)
        self._enqueue(cache, big, early)
        # 20 free: big needs 26 and is refused; nothing drains yet, so the
        # request behind it loads (12).
        self._load_admission(cache, [big, early])
        assert [h.rid for h in owned.loads] == ["early"] and owned.draining is None
        self._enqueue(cache, late)
        ops = []
        cache._all_reduce_attn_groups = lambda value, op: ops.append(op)
        self._load_admission(cache, [late, early, big])
        assert torch.distributed.ReduceOp.MAX in ops
        assert owned.draining == big.cache_request_handle
        assert owned.drain_reserve() == 26
        assert owned.waiting[late.cache_request_handle][0] == "drain"
        assert owned.waiting_reason([late]) == "drain"
        assert [h.rid for h in owned.loads] == ["early"]
        assert owned.counters["drains_started"] == 1
        # Room appears: big loads, the drain ends, and the pass goes on to late.
        allocator.free(held)
        self._load_admission(cache, [late, early, big])
        assert [h.rid for h in owned.loads] == ["early", "big", "late"]
        assert owned.draining is None and owned.drain_reserve() == 0

    def test_drain_ends_when_its_request_leaves(self):
        cache, backend, allocator = self._fixture(
            SGLANG_LINKER_OWNED_DRAIN_AFTER_S=0.0, SGLANG_LINKER_OWNED_GATE_WAIT_S=1e9
        )
        owned = cache.linker.owned
        held = allocator.alloc(KV - 20)
        big = self._request("big", BIG, start=100)
        late = self._request("late", start=500)
        self._enqueue(cache, big, late)
        self._load_admission(cache, [big])
        self._load_admission(cache, [big, late])
        assert owned.draining == big.cache_request_handle and not owned.loads
        cache.linker.release_request(big.cache_request_handle)
        assert owned.draining is None and owned.drain_reserve() == 0
        self._load_admission(cache, [late])
        assert [h.rid for h in owned.loads] == ["late"]
        allocator.free(held)

    def test_drain_reserve_keeps_requests_without_a_load_out_of_the_room(self):
        for drain_after, admitted in ((0.0, []), (-1.0, ["plain"])):
            with self.subTest(drain_after=drain_after):
                cache, backend, allocator = self._fixture(
                    SGLANG_LINKER_OWNED_DRAIN_AFTER_S=drain_after,
                    SGLANG_LINKER_OWNED_GATE_WAIT_S=1e9,
                )
                owned = cache.linker.owned
                backend.lookup.side_effect = lambda rid, transfers: (
                    [] if rid == "plain" else list(range(1, len(transfers[0].keys) + 1))
                )
                held = allocator.alloc(KV - 20)
                big = self._request("big", BIG, start=100)
                plain = self._request("plain", start=400)
                self._enqueue(cache, big, plain)
                self._load_admission(cache, [big])
                ran = self._scheduler_pass(cache, allocator, [big, plain])
                assert [r.rid for r in ran] == admitted
                assert (owned.draining is not None) == (drain_after >= 0)
                for req in ran:
                    cache.unlock(req.lock)
                allocator.free(held)

    def test_async_lookup_keeps_the_store_call_off_the_scheduling_pass(self):
        cache, backend, allocator = self._fixture(async_lookup=True)
        owned = cache.linker.owned
        req = self._request("a")
        handle = req.cache_request_handle
        self._enqueue(cache, req)
        ops = []
        reduce = cache._all_reduce_attn_groups
        cache._all_reduce_attn_groups = lambda value, op: (
            ops.append(op),
            reduce(value, op),
        )[1]
        self._load_admission(cache, [req])
        # Asked, not answered: no synchronous lookup, no slots, no read, and
        # admission does not take the request.
        assert backend.submit_lookup.call_count == 1 and not backend.lookup.called
        assert handle in owned.pending_lookups and not owned.loads
        assert owned.pending_reason(handle) == "lookup_pending"
        assert not cache.check_prefetch_progress(handle)
        assert owned.busy()
        self._load_admission(cache, [req])
        assert backend.submit_lookup.call_count == 1 and not owned.loads
        # The answer is taken through a MIN reduce, then the gate runs.
        ops.clear()
        future = backend.lookup_futures[0]
        future.set_result(list(range(1, future.pages + 1)))
        self._load_admission(cache, [req])
        assert torch.distributed.ReduceOp.MIN in ops
        assert not owned.pending_lookups and [h.rid for h in owned.loads] == ["a"]
        assert owned.counters["lookups"] == 1
        backend.futures[0].set_result(True)
        cache.check_hicache_events()
        adder, _ = self._admission_pass(cache, allocator, [req])
        assert adder.can_run_list == [req] and req.storage_hit_length == 6
        cache.unlock(req.lock)
        cache.linker.private_load_indices.pop(req.rid)

    def test_async_lookup_that_fails_is_late_or_is_refused_computes(self):
        for case in ("raises", "late", "refused"):
            with self.subTest(case=case):
                env = (
                    {"SGLANG_LINKER_OWNED_READ_TIMEOUT_S": 0.0}
                    if case == "late"
                    else {}
                )
                cache, backend, allocator = self._fixture(async_lookup=True, **env)
                owned = cache.linker.owned
                if case == "refused":
                    backend.submit_lookup = MagicMock(return_value=None)
                req = self._request("a")
                handle = req.cache_request_handle
                self._enqueue(cache, req)
                self._load_admission(cache, [req])
                if case == "raises":
                    backend.lookup_futures[0].set_exception(RuntimeError("store"))
                self._load_admission(cache, [req])
                assert not owned.pending_lookups and not owned.loads
                assert owned.plain[handle] == 0
                assert cache.check_prefetch_progress(handle)
                assert not backend.prefetch.called
                if case == "late":
                    assert backend.lookup_futures[0].cancelled()
                    assert owned.counters["lookups_timed_out"] == 1

    def test_async_lookup_is_dropped_with_its_request(self):
        cache, backend, allocator = self._fixture(async_lookup=True)
        owned = cache.linker.owned
        req = self._request("a")
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        cache.linker.release_request(req.cache_request_handle)
        assert not owned.pending_lookups and backend.lookup_futures[0].cancelled()
        assert not owned.busy()
        other = self._request("b", start=400)
        self._enqueue(cache, other)
        self._load_admission(cache, [other])
        cache.reset()
        assert not owned.pending_lookups and backend.lookup_futures[1].cancelled()

    def test_load_issued_long_after_its_lookup_asks_the_store_again(self):
        for case, answer, pages in (("whole", [1, 2, 3], 3), ("shorter", [1], 1)):
            with self.subTest(case=case):
                cache, backend, allocator = self._fixture(
                    SGLANG_LINKER_OWNED_REPROBE_AFTER_S=0.0,
                    SGLANG_LINKER_OWNED_DRAIN_AFTER_S=-1.0,
                )
                owned = cache.linker.owned
                held = allocator.alloc(KV - 10)
                req = self._request("a")
                handle = req.cache_request_handle
                self._enqueue(cache, req)
                # Refused by the gate: looked up once, nothing issued.
                self._load_admission(cache, [req])
                assert backend.lookup.call_count == 1 and not owned.loads
                allocator.free(held)
                backend.lookup.side_effect = lambda rid, transfers: list(answer)
                ops = []
                reduce = cache._all_reduce_attn_groups
                cache._all_reduce_attn_groups = lambda value, op: (
                    ops.append(op),
                    reduce(value, op),
                )[1]
                self._load_admission(cache, [req])
                # The clock reading is agreed, then the store is asked about
                # exactly the pages about to be read.
                assert torch.distributed.ReduceOp.MAX in ops
                assert backend.lookup.call_count == 2
                assert len(backend.lookup.call_args.args[1][0].keys) == 3
                load = owned.loads[handle]
                assert (load.start, load.end) == (0, pages * PAGE)
                assert len(backend.prefetch.call_args.args[0][0].keys) == pages
                assert owned.counters["reprobes"] == 1
                assert owned.counters["reprobe_lost_pages"] == 3 - pages
                assert owned.ledger_tokens() == self._tail_of(req, pages * PAGE)
                backend.futures[0].set_result(True)
                cache.check_hicache_events()
                adder, _ = self._admission_pass(cache, allocator, [req])
                assert adder.can_run_list == [req]
                assert req.storage_hit_length == pages * PAGE
                cache.unlock(req.lock)
                cache.linker.private_load_indices.pop(req.rid)

    def _tail_of(self, req, end):
        return len(req.origin_input_ids) - end + 1 + 2 * PAGE

    def test_span_the_store_dropped_while_waiting_is_computed(self):
        cache, backend, allocator = self._fixture(
            SGLANG_LINKER_OWNED_REPROBE_AFTER_S=0.0,
            SGLANG_LINKER_OWNED_DRAIN_AFTER_S=-1.0,
        )
        owned = cache.linker.owned
        held = allocator.alloc(KV - 10)
        req = self._request("a")
        handle = req.cache_request_handle
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        allocator.free(held)
        backend.lookup.side_effect = lambda rid, transfers: []
        self._load_admission(cache, [req])
        assert not owned.loads and not backend.prefetch.called
        assert owned.plain[handle] == 0 and owned.counters["plain_reprobe_empty"] == 1
        assert owned.counters["reprobe_lost_pages"] == 3
        assert cache.check_prefetch_progress(handle)
        # The prefix lock taken for the gate was given back.
        self._assert_balanced(cache, allocator)

    def test_fresh_lookup_is_not_asked_again_and_the_switch_is_off_by_default(self):
        cache, backend, allocator = self._fixture(
            SGLANG_LINKER_OWNED_REPROBE_AFTER_S=3600.0
        )
        req = self._request("a")
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        assert backend.lookup.call_count == 1 and cache.linker.owned.loads
        assert cache.linker.owned.counters["reprobes"] == 0
        assert envs.SGLANG_LINKER_OWNED_REPROBE_AFTER_S.default < 0

    # ---- failure, timeout, abort ----

    def test_failed_read_frees_slots_ledger_and_lock_and_the_request_computes(self):
        for outcome in ("local-failure", "peer-failure", "peer-pending"):
            with self.subTest(outcome=outcome):
                cache, backend, allocator = self._fixture()
                owned = cache.linker.owned
                req = self._request("a")
                handle = req.cache_request_handle
                self._publish_prefix(cache, backend, allocator, req, 2)
                self._enqueue(cache, req)
                self._load_admission(cache, [req])
                assert self._free(allocator) == KV - 2 - 4
                backend.futures[0].set_result(outcome != "local-failure")

                def reduce(verdict, op, outcome=outcome):
                    if op != torch.distributed.ReduceOp.MIN or verdict.dim() != 2:
                        return
                    if outcome == "peer-failure":
                        verdict[..., 1] = 0
                    elif outcome == "peer-pending":
                        verdict[..., 0] = 0

                cache._all_reduce_attn_groups = reduce
                cache.check_hicache_events()
                if outcome == "peer-pending":
                    # A peer still writes: this rank keeps slots and prefix lock.
                    assert self._free(allocator) == KV - 6
                    assert not cache.check_prefetch_progress(handle)
                    cache.evict(EvictParams(num_tokens=KV))
                    assert self._device_prefix(cache, req) == 2
                    cache._all_reduce_attn_groups = lambda value, op: None
                    cache.check_hicache_events()
                    assert owned.is_ready(handle)
                    cache.linker.release_request(handle)
                else:
                    assert not owned.loads and owned.ledger_tokens() == 0
                    assert owned.counters["dropped_read_failed"] == 1
                    assert cache.check_prefetch_progress(handle)
                    adder, _ = self._admission_pass(cache, allocator, [req])
                    assert adder.can_run_list == [req] and req.prefix_len == 2
                    assert adder.log_input_tokens == 5
                    cache.unlock(req.lock)
                # The prefix lock is gone with the load.
                assert self._free(allocator) == KV - 2
                cache.evict(EvictParams(num_tokens=KV))
                assert self._free(allocator) == KV
                self._assert_balanced(cache, allocator)
                cache.sanity_check()

    def test_abort_frees_only_after_the_writer_stopped(self):
        for stage in ("queued", "running", "ready"):
            with self.subTest(stage=stage):
                cache, backend, allocator = self._fixture()
                owned = cache.linker.owned
                req = self._request("a")
                handle = req.cache_request_handle
                self._enqueue(cache, req)
                self._load_admission(cache, [req])
                future = backend.futures[0]
                if stage == "running":
                    assert future.set_running_or_notify_cancel()
                elif stage == "ready":
                    future.set_result(True)
                    cache.check_hicache_events()
                cache.finish(handle, CacheRequestOutcome.ABORT)
                # The reservation goes at once.
                assert owned.ledger_tokens() == 0
                if stage == "ready":
                    assert self._free(allocator) == KV and not owned.loads
                    assert owned.counters["released_ready_tokens"] == 6
                else:
                    # Slots stay until the reduce says every rank stopped writing.
                    assert self._free(allocator) == KV - 6
                    assert cache.linker.reads_in_flight()
                    if stage == "running":
                        cache.check_hicache_events()
                        assert self._free(allocator) == KV - 6
                        future.set_result(True)
                    else:
                        assert future.cancelled()
                    cache.check_hicache_events()
                assert self._free(allocator) == KV and not owned.loads
                assert not cache.linker.reads_in_flight()
                assert not owned.arrival and not owned.plain and not owned.waiting
                assert owned.counters["lost_tokens"] == 0
                self._assert_balanced(cache, allocator)
                cache.sanity_check()

    def test_read_timeout_cancels_and_frees_when_the_read_ends(self):
        cache, backend, allocator = self._fixture(
            SGLANG_LINKER_OWNED_READ_TIMEOUT_S=0.0
        )
        owned = cache.linker.owned
        req = self._request("a")
        handle = req.cache_request_handle
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        assert backend.futures[0].set_running_or_notify_cancel()
        cache.check_hicache_events()
        load = owned.loads[handle]
        assert load.discard and load.stop_reason == "read_timeout"
        assert self._free(allocator) == KV - 6 and owned.ledger_tokens() == 0
        # A late success is not used: the timeout verdict was agreed first.
        backend.futures[0].set_result(True)
        cache.check_hicache_events()
        assert not owned.loads and self._free(allocator) == KV
        assert owned.counters["dropped_read_timeout"] == 1
        assert cache.check_prefetch_progress(handle)
        # It is not sent back to load admission.
        self._load_admission(cache, [req])
        assert backend.prefetch.call_count == 1

    def test_refused_submission_frees_and_computes(self):
        cache, backend, allocator = self._fixture()
        backend.prefetch = MagicMock(return_value=None)
        req = self._request("a")
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        owned = cache.linker.owned
        assert not owned.loads and self._free(allocator) == KV
        assert owned.counters["dropped_submit_refused"] == 1
        assert cache.check_prefetch_progress(req.cache_request_handle)
        self._assert_balanced(cache, allocator)

    def test_reset_frees_every_load(self):
        cache, backend, allocator = self._fixture()
        a, b = self._request("a"), self._request("b", start=400)
        self._enqueue(cache, a, b)
        self._load_admission(cache, [a, b])
        backend.futures[0].set_result(True)
        cache.check_hicache_events()
        backend.futures[1].set_result(False)
        cache.linker.reset()
        owned = cache.linker.owned
        assert not owned.loads and not owned.arrival and owned.ledger_tokens() == 0
        assert self._free(allocator) == KV
        self._assert_balanced(cache, allocator)

    # ---- the device/store split ----

    def test_split_is_taken_at_load_admission_and_the_prefix_is_locked(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        req = self._request("a")
        other = self._request("o")
        self._publish_prefix(cache, backend, allocator, req, 2, 4)
        self._enqueue(cache, req)
        # Evicted between arrival and load admission: the read covers it.
        cache.evict(EvictParams(num_tokens=2))
        assert self._device_prefix(cache, req) == 2
        self._load_admission(cache, [req])
        load = owned.loads[req.cache_request_handle]
        assert (load.start, load.end) == (2, 6)
        assert len(backend.lookup.call_args.args[1][0].keys) == 2
        # From here the device prefix cannot go.
        cache.evict(EvictParams(num_tokens=KV))
        assert self._device_prefix(cache, req) == 2
        backend.futures[0].set_result(True)
        cache.check_hicache_events()
        adder, _ = self._admission_pass(cache, allocator, [req])
        assert adder.can_run_list == [req]
        assert (req.prefix_len, req.kv.cache_protected_len) == (6, 2)
        assert (req.storage_hit_length, req.storage_hit_start) == (4, 2)
        assert adder.log_device_hit_tokens == 2 and adder.log_storage_hit_tokens == 4
        prefix = self._run_and_publish(cache, req)
        assert self._device_prefix(cache, other) == 6
        assert len(prefix) == 6
        self._assert_balanced(cache, allocator)
        cache.sanity_check()

    def test_device_held_prefix_is_renewed_once_per_request_when_enabled(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                cache, backend, allocator = self._fixture()
                backend.renew_prefix_on_lookup = enabled
                # The store has lost one page of what the device holds.
                backend.renew = MagicMock(
                    side_effect=lambda transfers: len(transfers[0].keys) - 1
                )
                loader = self._request("a")  # 2 tokens on the device, 4 in the store
                self._publish_prefix(cache, backend, allocator, loader, 2)
                hit = self._request("h", 5, start=400)  # every full page on the device
                self._publish_prefix(cache, backend, allocator, hit, 4)
                self._enqueue(cache, loader, hit)
                self._load_admission(cache, [loader, hit])
                self._load_admission(cache, [loader, hit])
                assert cache.linker.owned.plain[hit.cache_request_handle] == 4
                assert loader.cache_request_handle in cache.linker.owned.loads
                if not enabled:
                    backend.renew.assert_not_called()
                    continue
                # One renewal per request, over the pages the device holds:
                # one page for the loader, two for the device hit.
                pages = sorted(
                    len(call.args[0][0].keys) for call in backend.renew.call_args_list
                )
                assert pages == [1, 2]
                assert dict(cache.linker.renew_stats) == {
                    "requests": 2,
                    "pages": 3,
                    "broken_requests": 2,
                    "missing_pages": 2,
                }
                assert cache.linker.owned.state()["renew_missing_pages"] == 2
                cache.linker.release_request(hit.cache_request_handle)
                assert hit.cache_request_handle not in cache.linker.owned.renewed

    # ---- draft tail: draft KV kept for the last window of a prompt ----

    def _tail_fixture(self):
        cache, backend, allocator = self._fixture()
        # A window of one page: a prompt of L tokens needs draft KV from page
        # (L - 2) // 2 on.
        backend.draft_tail = DraftStoreTail(PAGE, PAGE)
        return cache, backend, allocator

    def test_draft_tail_rides_the_lookup_and_the_load(self):
        cache, backend, allocator = self._tail_fixture()
        req = self._request("a")  # 7 tokens: pages 0-2 in the store, tail = page 2
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        (_, lookups), _ = backend.lookup.call_args
        assert [t.tail_from for t in lookups] == [2]
        ((transfers,), _) = backend.prefetch.call_args
        kv = transfers[0]
        assert kv.name == PoolName.KV and kv.tail_from == 2
        # The two pages read without draft KV are remembered by their slots.
        kv_pages = (kv.device_indices[::PAGE] // PAGE).tolist()
        assert backend.draft_tail.missing == set(kv_pages[:2])
        state = cache.linker.owned.state()
        assert state["draft_tail_pages_without_draft"] == 2
        assert state["draft_tail_loaded_pages"] == 3
        assert state["draft_tail_loaded_draft_pages"] == 1

    def test_waiting_request_asks_the_store_again_and_takes_a_longer_answer(self):
        cache, backend, allocator = self._fixture(
            SGLANG_LINKER_OWNED_RELOOKUP_AFTER_S=0
        )
        # Nothing in the store when the request arrives: it would compute.
        backend.lookup = MagicMock(return_value=[])
        req = self._request("a")
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        owned = cache.linker.owned
        request = req.cache_request_handle
        assert owned.plain[request] == 0 and not backend.prefetch.called
        # Another rank has written two pages since.
        backend.lookup = MagicMock(return_value=[1, 2])
        ops = []
        reduce = cache._all_reduce_attn_groups
        cache._all_reduce_attn_groups = lambda value, op: (
            ops.append(op),
            reduce(value, op),
        )[1]
        self._load_admission(cache, [req])
        assert torch.distributed.ReduceOp.MAX in ops
        assert request not in owned.plain
        load = owned.loads[request]
        assert (load.start, load.end) == (0, 2 * PAGE)
        assert owned.counters["relookups"] == 1
        assert owned.counters["relookup_longer"] == 1
        assert owned.counters["relookup_gained_tokens"] == 2 * PAGE

    def test_request_waits_while_its_store_answer_keeps_growing(self):
        cache, backend, allocator = self._fixture(
            SGLANG_LINKER_OWNED_RELOOKUP_AFTER_S=0,
            SGLANG_LINKER_OWNED_FOLLOW_MAX_S=1000,
        )
        req = self._request("a", BIG)  # 10 pages in the prompt
        request = req.cache_request_handle
        owned = None
        # Another rank is writing the prompt: 0, 2, 5 pages, then it stops.
        for answer, reading in (
            ([], False),
            ([1, 2], False),
            ([1, 2, 3, 4, 5], False),
            ([1, 2, 3, 4, 5], True),
        ):
            backend.lookup = MagicMock(return_value=answer)
            if owned is None:
                self._enqueue(cache, req)
            self._load_admission(cache, [req])
            owned = cache.linker.owned
            assert (request in owned.loads) == reading, answer
        assert owned.loads[request].end == 5 * PAGE
        assert owned.counters["follows"] == 1
        assert request not in owned.following

    def test_following_ends_after_the_limit_and_when_the_prompt_is_covered(self):
        cache, backend, allocator = self._fixture(
            SGLANG_LINKER_OWNED_RELOOKUP_AFTER_S=0,
            SGLANG_LINKER_OWNED_FOLLOW_MAX_S=1000,
        )
        owned = cache.linker.owned
        req = self._request("a", BIG)
        backend.lookup = MagicMock(return_value=[])
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        backend.lookup = MagicMock(return_value=[1, 2])
        self._load_admission(cache, [req])
        request = req.cache_request_handle
        assert request in owned.following and request not in owned.loads
        # The wait has lasted longer than the limit: it reads what there is.
        owned.following[request] -= 2000
        backend.lookup = MagicMock(return_value=[1, 2, 3])
        self._load_admission(cache, [req])
        assert owned.counters["follows_timed_out"] == 1
        # The longer answer of this pass starts a new wait, so it reads next
        # time the answer stands still.
        self._load_admission(cache, [req])
        assert owned.loads[request].end == 3 * PAGE
        # A longer answer that covers the whole prompt is read at once.
        full = self._request("b", SMALL, start=500)
        backend.lookup = MagicMock(return_value=[])
        self._enqueue(cache, full)
        self._load_admission(cache, [full])
        backend.lookup = MagicMock(return_value=[1, 2, 3])
        self._load_admission(cache, [full])
        assert owned.loads[full.cache_request_handle].end == 3 * PAGE

    def test_waiting_request_keeps_its_answer_until_it_is_old(self):
        for after, calls in ((1000.0, 1), (-1.0, 1), (0.0, 3)):
            with self.subTest(after=after):
                cache, backend, allocator = self._fixture(
                    SGLANG_LINKER_OWNED_RELOOKUP_AFTER_S=after
                )
                backend.lookup = MagicMock(return_value=[])
                req = self._request("a")
                self._enqueue(cache, req)
                for _ in range(3):
                    self._load_admission(cache, [req])
                assert backend.lookup.call_count == calls
                assert cache.linker.owned.plain[req.cache_request_handle] == 0

    def test_a_request_with_a_read_under_way_is_not_asked_about_again(self):
        cache, backend, allocator = self._fixture(
            SGLANG_LINKER_OWNED_RELOOKUP_AFTER_S=0
        )
        req = self._request("a")
        self._enqueue(cache, req)
        for _ in range(3):
            self._load_admission(cache, [req])
        assert backend.lookup.call_count == 1
        assert backend.prefetch.call_count == 1

    def test_lookup_log_names_the_request_and_sampled_pages(self):
        # Sample 1 in 1: every page hash is in the line.
        cache, backend, allocator = self._fixture(
            SGLANG_LINKER_OWNED_LOOKUP_LOG_SAMPLE=1
        )
        # The store has the first two of the three pages asked for.
        backend.lookup = MagicMock(return_value=[1, 2])
        req = self._request("a")
        hit = self._request("h", 5, start=400)
        self._publish_prefix(cache, backend, allocator, hit, 4)
        self._enqueue(cache, req, hit)
        with self.assertLogs(
            "sglang.srt.mem_cache.unified_cache.owned_load", "INFO"
        ) as logs:
            self._load_admission(cache, [req, hit])
        lookup = next(m for m in logs.output if "Linker owned lookup: rid=a " in m)
        self.assertIn("how=sync prompt=7 device=0 asked=3 hit=2 rank_hit=2", lookup)
        hashes = cache.linker.owned.lookups[req.cache_request_handle].hashes
        self.assertIn(f"sampled_hit=0:{hashes[0]},1:{hashes[1]}", lookup)
        self.assertRegex(lookup, r"first_missing=[0-9a-f]{64} ")
        self.assertRegex(lookup, r"sampled_missing=2:[0-9a-f]{64}$")
        plain = next(m for m in logs.output if "Linker owned plain: rid=h " in m)
        self.assertIn("prompt=5 device=4 reason=device_hit", plain)

    def test_lookup_log_is_off_by_default(self):
        cache, backend, allocator = self._fixture()
        req = self._request("a")
        self._enqueue(cache, req)
        with self.assertNoLogs("sglang.srt.mem_cache.unified_cache.owned_load", "INFO"):
            self._load_admission(cache, [req])

    def test_draft_tail_is_off_without_the_switch(self):
        cache, backend, allocator = self._fixture()
        req = self._request("a")
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        (_, lookups), _ = backend.lookup.call_args
        ((transfers,), _) = backend.prefetch.call_args
        assert [t.tail_from for t in lookups + transfers] == [None, None]
        assert not any(
            key.startswith("draft_tail") for key in cache.linker.owned.state()
        )

    def test_device_page_without_draft_caps_the_prefix_of_a_request_that_needs_it(
        self,
    ):
        cache, backend, allocator = self._tail_fixture()
        hit = self._request("h", 5, start=400)  # window = page 1
        self._publish_prefix(cache, backend, allocator, hit, 4)
        long = self._request("l", 9, start=400)  # window = page 3: past the device
        node = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(hit.origin_input_ids[:4]))
        ).last_device_node
        slots = cache.path_device_indices(node)
        # Page 1 of the prefix was read from the store without its draft KV.
        backend.draft_tail.missing = {int(slots[PAGE]) // PAGE}
        ops = []
        reduce = cache._all_reduce_attn_groups
        cache._all_reduce_attn_groups = lambda value, op: (
            ops.append(op),
            reduce(value, op),
        )[1]
        self._enqueue(cache, hit, long)
        self._load_admission(cache, [hit, long])
        owned = cache.linker.owned
        assert hit.draft_tail_prefix_cap == PAGE
        assert torch.distributed.ReduceOp.MIN in ops
        # The request computes from the cap on (the cap bounds its key too).
        assert owned.plain[hit.cache_request_handle] == PAGE
        assert hit.cache_request_handle not in owned.loads
        assert owned.counters["draft_tail_device_caps"] == 1
        assert owned.counters["draft_tail_capped_tokens"] == PAGE
        # The cap holds when the request is matched again.
        hit.init_next_round_input(cache, cow_mamba=False)
        assert hit.prefix_len == PAGE
        # A request whose window lies past that page keeps the whole prefix.
        assert getattr(long, "draft_tail_prefix_cap", None) is None
        assert owned.loads[long.cache_request_handle].start == 2 * PAGE

    def test_insert_writes_draft_for_the_inserting_prompt_s_tail_only(self):
        cache, backend, allocator = self._tail_fixture()
        backend.offload = MagicMock(return_value=True)
        req = self._request("a")  # 7 tokens: tail = page 2
        req.full_untruncated_fill_ids = req.origin_input_ids
        cache.linker.insert_req = req
        self._publish_prefix(cache, backend, allocator, req, 6)
        (transfers,), _ = backend.offload.call_args
        kv = next(t for t in transfers if t.name == PoolName.KV)
        assert len(kv.keys) == 3 and kv.tail_from == 2
        assert backend.draft_tail.stats["offload_draft_pages"] == 1
        # No inserting request known: every page keeps its draft KV.
        cache.linker.insert_req = None
        other = self._request("b", start=300)
        self._publish_prefix(cache, backend, allocator, other, 6)
        (transfers,), _ = backend.offload.call_args
        assert next(t for t in transfers if t.name == PoolName.KV).tail_from == 0

    def test_insert_never_writes_draft_from_rows_that_hold_none(self):
        cache, backend, allocator = self._tail_fixture()
        backend.offload = MagicMock(return_value=True)
        req = self._request("a", 5)  # tail = page 1
        req.full_untruncated_fill_ids = req.origin_input_ids
        cache.linker.insert_req = req
        # Every slot is marked: whichever the insert takes holds no draft KV.
        backend.draft_tail.missing = set(range(KV // PAGE))
        self._publish_prefix(cache, backend, allocator, req, 4)
        (transfers,), _ = backend.offload.call_args
        kv = next(t for t in transfers if t.name == PoolName.KV)
        assert kv.tail_from == len(kv.keys) == 2
        assert backend.draft_tail.stats["offload_pages_without_draft"] == 1

    def test_pages_a_request_computed_carry_draft_again(self):
        cache, backend, allocator = self._tail_fixture()
        tail = backend.draft_tail
        tail.missing = {5, 6, 7, 8}
        values = torch.arange(5 * PAGE, 9 * PAGE)  # KV pages 5..8
        req = SimpleNamespace(
            kv=SimpleNamespace(cache_protected_len=0),
            storage_hit_start=0,
            storage_hit_length=2 * PAGE,  # pages 5, 6 were loaded
        )
        cache.linker.begin_insert(req, values)
        assert cache.linker.insert_req is req
        assert tail.missing == {5, 6}
        cache.linker.end_insert()
        assert cache.linker.insert_req is None
        # A device prefix the request did not compute keeps its marks.
        req = SimpleNamespace(
            kv=SimpleNamespace(cache_protected_len=PAGE), storage_hit_start=None
        )
        cache.linker.begin_insert(req, values[: 2 * PAGE])
        assert tail.missing == {5}

    # ---- prefill draft tail pool: the draft pool holds last-window pages only ----

    def _pool_fixture(self, draft_pages=8, request_rows=2, **env):
        cache, backend, allocator = self._fixture(**env)
        pages = PrefillDraftTailPages(
            draft_pages=draft_pages,
            target_pages=128,
            page_size=PAGE,
            window=PAGE,  # a request holds at most 2 pages
            request_rows=request_rows,
        )
        backend.draft_tail = DraftStoreTail(PAGE, PAGE, pages=pages)
        return cache, backend, allocator, pages

    def test_pool_load_maps_and_holds_its_tail_until_the_request_leaves(self):
        cache, backend, allocator, pages = self._pool_fixture()
        req = self._request("a")  # 7 tokens: pages 0-2 in the store, tail = page 2
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        ((transfers,), _) = backend.prefetch.call_args
        kv_pages = (transfers[0].device_indices[::PAGE] // PAGE).tolist()
        request = req.cache_request_handle
        assert [pages.mapped(p) for p in kv_pages] == [False, False, True]
        assert pages.held(("load", request)) == kv_pages[2:]
        state = cache.linker.owned.state()
        assert state["draft_pool_pinned"] == 1 and state["draft_pool_pending_pins"] == 1
        # The read lands and the request is admitted: the request holds the page.
        backend.futures[0].set_result(True)
        cache.check_hicache_events()
        adder, results = self._admission_pass(cache, allocator, [req])
        assert adder.can_run_list == [req]
        assert pages.held(request) == kv_pages[2:]
        assert pages.held(("load", request)) == []
        assert pages.state()["pending_pins"] == 0
        cache.linker.release_request(request)
        assert pages.state()["pinned"] == 0 and pages.mapped(kv_pages[2])

    def test_pool_dropped_load_lets_its_pages_go(self):
        cache, backend, allocator, pages = self._pool_fixture()
        req = self._request("a")
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        request = req.cache_request_handle
        assert pages.state()["pinned"] == 1
        # The request leaves while the read is in flight: the read keeps the
        # page it writes until it has stopped.
        cache.linker.release_request(request)
        assert pages.state()["pinned"] == 1
        cache.check_hicache_events()
        assert not cache.linker.owned.loads
        assert pages.state()["pinned"] == 0

    def test_pool_load_waits_when_no_draft_page_is_left_for_it(self):
        cache, backend, allocator, pages = self._pool_fixture(
            draft_pages=6, request_rows=2, SGLANG_LINKER_OWNED_GATE_WAIT_S=60
        )
        assert pages.pending_budget == 2
        pages.place(("load", "other"), [60, 61], 0, admitted=False)
        req = self._request("a")
        self._enqueue(cache, req)
        free = self._free(allocator)
        self._load_admission(cache, [req])
        owned = cache.linker.owned
        request = req.cache_request_handle
        backend.prefetch.assert_not_called()
        assert request not in owned.loads and request not in owned.plain
        assert owned.waiting[request][0] == "draft_pages"
        assert owned.counters["dropped_draft_pages_short"] == 1
        assert self._free(allocator) == free  # the load's slots went back
        # The other load is adopted or dropped: the read is issued.
        pages.release(("load", "other"))
        self._load_admission(cache, [req])
        assert request in owned.loads
        assert request not in owned.draft_page_waits

    def test_pool_device_prefix_is_capped_at_a_page_without_draft(self):
        cache, backend, allocator, pages = self._pool_fixture()
        hit = self._request("h", 5, start=400)  # window = page 1
        self._publish_prefix(cache, backend, allocator, hit, 4)
        self._enqueue(cache, hit)
        self._load_admission(cache, [hit])
        owned = cache.linker.owned
        # The pages were published without draft KV (computed below a window).
        assert hit.draft_tail_prefix_cap == PAGE
        assert owned.plain[hit.cache_request_handle] == PAGE
        assert owned.counters["draft_tail_device_caps"] == 1

    def test_pool_gate_holds_the_window_of_a_device_hit(self):
        cache, backend, allocator, pages = self._pool_fixture()
        hit = self._request("h", 5, start=400)  # window = page 1
        self._publish_prefix(cache, backend, allocator, hit, 4)
        node = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(hit.origin_input_ids[:4]))
        ).last_device_node
        kv_pages = (cache.path_device_indices(node)[::PAGE] // PAGE).tolist()
        # An earlier request left its last window there.
        pages.place("earlier", kv_pages[1:], 0, admitted=True)
        pages.release("earlier")
        self._enqueue(cache, hit)
        self._load_admission(cache, [hit])
        owned = cache.linker.owned
        request = hit.cache_request_handle
        assert getattr(hit, "draft_tail_prefix_cap", None) is None
        assert owned.plain[request] == 2 * PAGE
        hit.init_next_round_input(cache)
        assert owned.draft_tail_gate(hit)
        assert owned.tail_gate_pages[request] == kv_pages[1:]
        owned.commit(hit)
        assert pages.held(request) == kv_pages[1:] and pages.is_admitted(request)
        cache.linker.release_request(request)
        assert pages.state()["pinned"] == 0

    def test_pool_gate_caps_a_request_whose_window_was_given_away(self):
        cache, backend, allocator, pages = self._pool_fixture()
        hit = self._request("h", 5, start=400)
        self._publish_prefix(cache, backend, allocator, hit, 4)
        node = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(hit.origin_input_ids[:4]))
        ).last_device_node
        kv_pages = (cache.path_device_indices(node)[::PAGE] // PAGE).tolist()
        pages.place("earlier", kv_pages[1:], 0, admitted=True)
        pages.release("earlier")
        self._enqueue(cache, hit)
        self._load_admission(cache, [hit])  # the early check passes
        owned = cache.linker.owned
        request = hit.cache_request_handle
        # While it queued the pool gave the page to other requests.
        pages.place("x", list(range(40, 48)), 0, admitted=True)
        assert not pages.mapped(kv_pages[1])
        hit.init_next_round_input(cache)
        assert not owned.draft_tail_gate(hit)
        assert hit.draft_tail_prefix_cap == PAGE
        assert owned.counters["draft_tail_gate_caps"] == 1
        assert request not in owned.tail_gate_pages
        # The next pass matches up to the cap, load admission takes the
        # request back, and the gate lets it through from there.
        hit.init_next_round_input(cache)
        assert hit.prefix_len == PAGE
        assert not owned.plain_prefix_kept(hit)
        self._load_admission(cache, [hit])
        assert owned.plain[request] == PAGE
        hit.init_next_round_input(cache)
        assert owned.draft_tail_gate(hit)
        assert owned.tail_gate_pages[request] == []

    def test_pool_store_write_holds_its_draft_pages_until_acknowledged(self):
        cache, backend, allocator, pages = self._pool_fixture()
        backend.offload = MagicMock(return_value=True)
        req = self._request("a")  # 7 tokens: tail = page 2
        req.full_untruncated_fill_ids = req.origin_input_ids
        cache.linker.insert_req = req
        key = RadixKey(req.origin_input_ids[:6])
        full = getattr(allocator, "full_attn_allocator", allocator)
        value = full.alloc(6)
        kv_pages = (value[::PAGE] // PAGE).tolist()
        # The prefill forward placed the request's pages.
        pages.place(req.cache_request_handle, kv_pages, 2, admitted=True)
        cache.insert(InsertParams(key=key, value=value))
        (transfers,), _ = backend.offload.call_args
        kv = next(t for t in transfers if t.name == PoolName.KV)
        assert kv.tail_from == 2
        pending = cache.linker.pending_offloads[-1]
        assert pages.held(pending.draft_pin) == kv_pages[2:]
        # The request leaves before the store has the page.
        cache.linker.release_request(req.cache_request_handle)
        assert pages.state()["pinned"] == 1
        backend.num_completed_offloads = MagicMock(return_value=1)
        backend.pop_completed_offload = MagicMock(return_value=True)
        cache.check_hicache_events()
        assert pages.state()["pinned"] == 0

    def test_pool_store_write_skips_pages_without_draft(self):
        cache, backend, allocator, pages = self._pool_fixture()
        backend.offload = MagicMock(return_value=True)
        # No inserting request known, and nothing placed: no page has draft KV.
        other = self._request("b", start=300)
        self._publish_prefix(cache, backend, allocator, other, 6)
        (transfers,), _ = backend.offload.call_args
        kv = next(t for t in transfers if t.name == PoolName.KV)
        assert kv.tail_from == len(kv.keys) == 3
        assert cache.linker.pending_offloads[-1].draft_pin is None

    def test_pool_rebind_moves_draft_pages_to_the_tree_s_slots(self):
        cache, backend, allocator, pages = self._pool_fixture()
        pages.place("a", [10, 11], 0, admitted=True)
        req = SimpleNamespace(cache_request_handle="a")
        old = torch.arange(10 * PAGE, 12 * PAGE)
        new = torch.cat([torch.arange(20 * PAGE, 21 * PAGE), old[PAGE:]])
        cache.linker.note_rebind(req, old, new)
        assert not pages.mapped(10) and pages.mapped(20)
        assert pages.held("a") == [11, 20]

    def test_renewal_writes_back_device_pages_the_store_lost(self):
        cache, backend, allocator = self._fixture()
        backend.renew_prefix_on_lookup = True
        backend.heal_prefix_on_renew = True
        # The store has only the first of the two pages the device holds.
        backend.renew = MagicMock(return_value=1)
        backend.offload = MagicMock(return_value=True)
        hit = self._request("h", 5, start=400)
        self._publish_prefix(cache, backend, allocator, hit, 4)
        backend.offload.reset_mock()
        self._enqueue(cache, hit)
        ops = []
        reduce = cache._all_reduce_attn_groups
        cache._all_reduce_attn_groups = lambda value, op: (
            ops.append(op),
            reduce(value, op),
        )[1]
        self._load_admission(cache, [hit])
        linker = cache.linker
        # One write of the missing page, built from the device copy, agreed
        # across ranks first.
        assert torch.distributed.ReduceOp.MIN in ops
        (transfers,), _ = backend.offload.call_args
        assert len(transfers) == 1 and transfers[0].name == PoolName.KV
        assert len(transfers[0].keys) == 1
        assert len(transfers[0].device_indices) == PAGE
        expected = cache.path_device_indices(hit.last_node)[PAGE : 2 * PAGE]
        assert torch.equal(transfers[0].device_indices, expected.to(torch.int64))
        assert linker.pending_offloads[-1].heal
        assert linker.renew_stats["heal_writes"] == 1
        assert linker.renew_stats["heal_pages"] == 1
        # The pages cannot leave the device before the write is acknowledged.
        cache.evict(EvictParams(num_tokens=KV))
        assert self._device_prefix(cache, hit) == 4
        assert sum(p.heal for p in linker.pending_offloads) == 1
        linker.commit_completed_offloads([True] * len(linker.pending_offloads))
        assert not linker.pending_offloads and linker.renew_stats["heal_done"] == 1
        cache.linker.release_request(hit.cache_request_handle)
        cache.evict(EvictParams(num_tokens=KV))
        assert self._device_prefix(cache, hit) == 0
        self._assert_balanced(cache, allocator)

    def test_repair_is_off_by_default_and_reset_releases_it(self):
        cache, backend, allocator = self._fixture()
        backend.renew_prefix_on_lookup = True
        backend.renew = MagicMock(return_value=0)
        backend.offload = MagicMock(return_value=True)
        hit = self._request("h", 5, start=400)
        self._publish_prefix(cache, backend, allocator, hit, 4)
        backend.offload.reset_mock()
        self._enqueue(cache, hit)
        self._load_admission(cache, [hit])
        backend.offload.assert_not_called()
        assert cache.linker.renew_stats["missing_pages"] == 2

        backend.heal_prefix_on_renew = True
        other = self._request("o", 5, start=400)
        self._enqueue(cache, other)
        self._load_admission(cache, [other])
        assert cache.linker.pending_offloads[-1].heal
        # A refused write takes no lock and leaves nothing pending.
        backend.offload = MagicMock(return_value=False)
        third = self._request("t", 5, start=400)
        self._enqueue(cache, third)
        pending = len(cache.linker.pending_offloads)
        self._load_admission(cache, [third])
        assert len(cache.linker.pending_offloads) == pending
        cache.reset()
        assert not cache.linker.pending_offloads

    def test_device_prefix_that_grew_during_the_read_trims_the_load(self):
        for grown, swa in ((2, False), (4, True), (6, False)):
            with self.subTest(grown=grown, swa=swa):
                cache, backend, allocator = self._fixture(swa=swa)
                owned = cache.linker.owned
                req = self._request("a")
                handle = req.cache_request_handle
                self._enqueue(cache, req)
                self._load_admission(cache, [req])
                slots = backend.prefetch.call_args.args[0][0].device_indices
                backend.futures[0].set_result(True)
                # Another request publishes the head of the same prompt.
                self._publish_prefix(cache, backend, allocator, req, grown)
                cache.check_hicache_events()
                req.init_next_round_input(cache)
                assert req.prefix_len == grown
                tail = owned.adopt(req)
                if grown == 6:
                    # Nothing left to take: dropped, nothing to compute either.
                    assert tail is None and not owned.loads
                    assert owned.counters["superseded_tokens"] == 6
                    assert cache.check_prefetch_progress(handle)
                    assert self._free(allocator) == KV - 6
                else:
                    assert tail == 6 and req.prefix_len == 6
                    assert owned.counters["superseded_tokens"] == grown
                    kept = cache.linker.private_load_indices[req.rid]
                    assert torch.equal(kept, slots[grown:])
                    assert torch.equal(
                        cache.prefix_device_indices(req)[grown:], slots[grown:]
                    )
                    assert self._free(allocator) == KV - grown - (6 - grown)
                    if swa:
                        assert allocator.swa_attn_allocator.available_size() == KV - 4
                    owned.unadopt(req)
                    cache.linker.release_request(handle)
                assert owned.counters["lost_tokens"] == 0
                self._assert_balanced(cache, allocator)

    def test_plain_request_that_loses_its_prefix_goes_back_to_load_admission(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        req = self._request("a")
        handle = req.cache_request_handle
        self._publish_prefix(cache, backend, allocator, req, 2, 4, 6)
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        # Whole prompt on the device: no lookup, no read.
        assert owned.plain[handle] == 6 and not backend.lookup.called
        assert cache.check_prefetch_progress(handle)
        cache.evict(EvictParams(num_tokens=4))
        adder, results = self._admission_pass(cache, allocator, [req])
        assert not adder.can_run_list and not results
        assert not cache.check_prefetch_progress(handle)
        assert owned.counters["plain_prefix_shrunk_tokens"] == 4
        self._load_admission(cache, [req])
        load = owned.loads[handle]
        assert (load.start, load.end) == (2, 6)

    def test_lookup_is_repeated_only_when_the_prefix_shrank_below_it(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        held = allocator.alloc(KV - 10)
        req = self._request("a")
        self._publish_prefix(cache, backend, allocator, req, 2)
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        self._load_admission(cache, [req])
        assert backend.lookup.call_count == 1
        assert owned.lookups[req.cache_request_handle].start == 2
        # The device prefix grows: the memo is reused, the split moves.
        self._publish_prefix(cache, backend, allocator, req, 4)
        allocator.free(held)
        self._load_admission(cache, [req])
        assert backend.lookup.call_count == 1
        load = owned.loads[req.cache_request_handle]
        assert (load.start, load.end) == (4, 6)
        assert len(backend.prefetch.call_args.args[0][0].keys) == 1

    def test_lookups_per_pass_are_bounded(self):
        cache, backend, allocator = self._fixture(
            SGLANG_LINKER_OWNED_LOOKUPS_PER_PASS=1
        )
        owned = cache.linker.owned
        a, b = self._request("a"), self._request("b", start=400)
        self._enqueue(cache, a, b)
        self._load_admission(cache, [a, b])
        assert [h.rid for h in owned.loads] == ["a"]
        assert not cache.check_prefetch_progress(b.cache_request_handle)
        assert owned.waiting_reason([b]) == "lookup_pending"
        self._load_admission(cache, [a, b])
        assert [h.rid for h in owned.loads] == ["a", "b"]

    # ---- prefill admission ----

    def test_holders_go_first_and_others_are_priced_against_the_ledger(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        holder = self._request("holder")
        plain = self._request("plain", 15, start=400)
        backend.lookup.side_effect = lambda rid, transfers: (
            [] if rid == "plain" else list(range(1, len(transfers[0].keys) + 1))
        )
        self._enqueue(cache, plain, holder)
        self._load_admission(cache, [plain, holder])
        assert owned.plain[plain.cache_request_handle] == 0
        backend.futures[0].set_result(True)
        cache.check_hicache_events()
        assert owned.ready_first([plain, holder]) == [holder, plain]
        # 20 free: the plain request (15 + 1 + pages) fits only by taking the
        # holder's reserved tail, so it is refused; the holder is not.
        held = allocator.alloc(KV - 6 - 20)
        adder, results = self._admission_pass(cache, allocator, [plain, holder])
        assert adder.can_run_list == [holder]
        assert results["plain"] == AddReqResult.NO_TOKEN
        assert owned.counters["loads_adopted"] == 1
        cache.unlock(holder.lock)
        allocator.free(held)

    def test_ready_request_refused_for_compute_budget_keeps_its_load(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        req = self._request("a")
        handle = req.cache_request_handle
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        backend.futures[0].set_result(True)
        cache.check_hicache_events()
        req.init_next_round_input(cache)
        assert owned.adopt(req) == 6 and req.prefix_len == 6
        owned.unadopt(req)
        assert req.prefix_len == 0 and not cache.linker.private_load_indices
        assert owned.is_ready(handle) and owned.ledger_tokens() == 6
        assert self._free(allocator) == KV - 6
        assert owned.counters["ready_not_admitted"] == 1
        adder, _ = self._admission_pass(cache, allocator, [req])
        assert adder.can_run_list == [req]
        cache.unlock(req.lock)

    def test_requeued_attempt_is_evaluated_afresh(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        req = self._request("a")
        self._enqueue(cache, req)
        self._load_admission(cache, [req])
        retry = self._request("a", attempt=1)
        self._enqueue(cache, retry)
        # The old attempt's read is discarded, the new one waits its turn.
        assert owned.loads[req.cache_request_handle].discard
        assert backend.futures[0].cancelled()
        cache.check_hicache_events()
        assert not owned.loads and self._free(allocator) == KV
        self._load_admission(cache, [retry])
        assert list(owned.loads) == [retry.cache_request_handle]

    # ---- the scheduler's own pass ----

    def test_scheduler_pass_reads_first_then_admits_holders_before_the_queue(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        backend.lookup.side_effect = lambda rid, transfers: (
            []
            if rid.startswith("plain")
            else list(range(1, len(transfers[0].keys) + 1))
        )
        plain = self._request("plain", start=400)
        a, b = self._request("a"), self._request("b", start=200)
        self._enqueue(cache, plain, a, b)
        # First pass: the reads are issued; only the request with nothing in
        # the store runs. The other two wait for their loads, they do not compute.
        assert self._scheduler_pass(cache, allocator, [plain, a, b]) == [plain]
        assert [h.rid for h in owned.loads] == ["a", "b"]
        assert owned.counters["underfill_loading"] == 1
        assert plain.prefix_len == 0 and plain.extend_len == SMALL
        cache.unlock(plain.lock)
        # A later arrival with nothing in the store is behind the holders.
        late = self._request("plain-late", start=600)
        self._enqueue(cache, late)
        backend.futures[1].set_result(True)
        assert self._scheduler_pass(cache, allocator, [late, a, b]) == [b, late]
        assert (b.prefix_len, b.extend_len) == (6, 1)
        assert owned.counters["underfill_loading"] == 2
        backend.futures[0].set_result(True)
        assert self._scheduler_pass(cache, allocator, [a]) == [a]
        assert (a.prefix_len, a.extend_len) == (6, 1)
        assert not owned.loads and owned.ledger_tokens() == 0
        assert owned.counters["passes"] == 3
        assert owned.counters["pass_tokens"] == SMALL + 1 + SMALL + 1
        assert owned.counters["underfill_queue_empty"] == 1
        assert owned.counters["loaded_tokens"] == owned.counters["adopted_tokens"] == 12
        assert owned.counters["lost_tokens"] == 0
        for req in (a, b, late):
            cache.unlock(req.lock)

    def test_scheduler_pass_looks_past_a_request_the_budget_refuses(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        backend.lookup.side_effect = lambda rid, transfers: []
        big = self._request("big", 41, start=100)
        small = self._request("small", start=400)
        self._enqueue(cache, big, small)
        # 30 free: the big request (41 tokens, priced whole) is refused for
        # memory; the small one behind it still runs in the same pass.
        held = allocator.alloc(KV - 30)
        assert self._scheduler_pass(cache, allocator, [big, small]) == [small]
        assert owned.counters["underfill_adder_memory"] == 1
        cache.unlock(small.lock)
        allocator.free(held)

    def _pass_reasons(self, cache, allocator, waiting):
        """The pass-fill reason the scheduler records for one real pass."""
        recorded = []

        def record(scheduler, pass_fill, adder):
            tokens = 0 if adder is None else adder.log_input_tokens
            recorded.append(pass_fill.reason(tokens))

        with patch.object(Scheduler, "_record_prefill_pass", record):
            ran = self._scheduler_pass(cache, allocator, waiting)
        return ran, recorded

    def test_pass_fill_reason_names_the_refused_request_and_the_pending_load(self):
        cache, backend, allocator = self._fixture()
        backend.lookup.side_effect = lambda rid, transfers: (
            list(range(1, len(transfers[0].keys) + 1)) if rid == "loader" else []
        )
        big = self._request("big", 41, start=100)
        small = self._request("small", start=400)
        self._enqueue(cache, big, small)
        held = allocator.alloc(KV - 30)
        ran, reasons = self._pass_reasons(cache, allocator, [big, small])
        assert ran == [small] and reasons == ["memory"]
        cache.unlock(small.lock)
        allocator.free(held)

        cache, backend, allocator = self._fixture()
        loader = self._request("loader", start=700)
        self._enqueue(cache, loader)
        # Its read is issued and has not landed: the pass admits no one.
        ran, reasons = self._pass_reasons(cache, allocator, [loader])
        assert ran == [] and reasons == ["loading"]
        assert cache.linker.owned.pending_reason(loader.cache_request_handle) == (
            "loading"
        )

    def test_scheduler_pass_sends_a_request_that_lost_its_prefix_back_to_the_gate(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        req = self._request("a")
        self._publish_prefix(cache, backend, allocator, req, 2, 4, 6)
        self._enqueue(cache, req)
        Scheduler._admit_owned_loads(self._scheduler(cache, [req]))
        assert owned.plain[req.cache_request_handle] == 6
        cache.evict(EvictParams(num_tokens=4))
        # The pass that finds the prefix gone admits nothing and computes
        # nothing; the next one has issued the read for what the store holds.
        assert self._scheduler_pass(cache, allocator, [req]) == []
        assert self._scheduler_pass(cache, allocator, [req]) == []
        load = owned.loads[req.cache_request_handle]
        assert (load.start, load.end) == (2, 6)
        backend.futures[0].set_result(True)
        assert self._scheduler_pass(cache, allocator, [req]) == [req]
        assert (req.prefix_len, req.extend_len) == (6, 1)
        cache.unlock(req.lock)

    # ---- scheduler hooks and counters ----

    def test_load_admission_reads_ahead_for_bootstrapping_requests(self):
        cache, backend, allocator = self._fixture()
        waiting, booting = self._request("w"), self._request("b", start=400)
        self._enqueue(cache, waiting, booting)
        self._load_admission(cache, [waiting], bootstrap=[booting])
        assert [h.rid for h in cache.linker.owned.loads] == ["w", "b"]

    def test_pass_fill_counters_and_state_line(self):
        cache, backend, allocator = self._fixture()
        owned = cache.linker.owned
        owned.note_pass(8192, "loading", 16384)
        owned.note_pass(3000, "loading", 16384)
        owned.note_pass(100, None)
        owned.note_pass(7999, "adder_memory", 8192)
        counters = owned.counters
        assert counters["passes"] == 4 and counters["passes_full"] == 1
        assert counters["pass_tokens"] == 8192 + 3000 + 100 + 7999
        assert counters["underfill_loading"] == 1
        assert counters["underfill_queue_empty"] == 1
        assert counters["underfill_adder_memory"] == 1
        assert counters["pass_tokens_ge_8000"] == 1
        assert counters["pass_tokens_ge_2000"] == 1
        assert counters["notfull_loading"] == 2
        assert "notfull_adder_memory" not in counters
        assert counters["pass_budget_tokens"] == 16384 * 2 + 8192
        state = owned.state()
        assert state["ledger_tokens"] == 0 and state["loading"] == 0
        with self.assertLogs(
            "sglang.srt.mem_cache.unified_cache.owned_load", "INFO"
        ) as logs:
            owned.log_interval_s = 0.0
            cache.check_hicache_events()
        assert "Linker owned state:" in logs.output[0]


def test_owned_is_a_valid_load_mode_and_prefetch_layer_wise_are_untouched():
    assert parse_linker_load_options({"load_mode": "owned"})[0] == "owned"
    for mode in ("prefetch", "layer_wise"):
        assert parse_linker_load_options({"load_mode": mode})[0] == mode
    try:
        parse_linker_load_options({"load_mode": "held"})
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown load mode was accepted")


class TestMooncakeOwnedRead(CustomTestCase):
    """The Mooncake linker reads an owned load on its load thread, outside any
    forward, like a prefetch; layer_wise still refuses the call."""

    def test_owned_read_lands_on_the_load_thread(self):
        def read(keys, pointers, sizes):
            assert threading.current_thread() is linker.load_thread
            for layer, (pointer, size) in enumerate(zip(pointers[0], sizes[0])):
                ctypes.memset(pointer, layer + 1, size)
            return [sum(sizes[0])]

        helper = linker_tests.TestMooncakePrefetch
        linker, buffers = helper._linker(self, read)
        linker.load_mode = "owned"
        assert helper._prefetch(self, linker).result(timeout=5)
        assert buffers[1][4:6].tolist() == [[2, 2], [2, 2]]
        linker.load_mode = "layer_wise"
        assert helper._prefetch(self, linker) is None


class TestMooncakeParallelReads(CustomTestCase):
    """`linker_read_threads` above 1: whole-prefix reads of different requests
    run at once, each into its own slots."""

    PAGES = ((0, 1), (2, 3), (4, 5), (6, 7))

    def _linker(self, read, workers):
        helper = linker_tests.TestMooncakePrefetch
        linker, buffers = helper._linker(self, read)
        linker.load_mode = "owned"
        linker.read_threads = workers
        linker.read_queue = Queue()
        linker.read_workers = [
            threading.Thread(target=linker.load_thread_func, args=(linker.read_queue,))
            for _ in range(workers)
        ]
        for worker in linker.read_workers:
            worker.start()

        def stop():
            for _ in linker.read_workers:
                linker.read_queue.put(None)
            for worker in linker.read_workers:
                worker.join(5)
                assert not worker.is_alive()

        self.addCleanup(stop)
        return linker, buffers

    def _read(self, linker, key, indices):
        transfer = linker_tests.PoolTransfer(
            name=PoolName.KV, keys=[key], device_indices=torch.tensor(indices)
        )
        ready = linker_tests.TransferReady([SimpleNamespace(synchronize=lambda: None)])
        with patch.object(linker, "record_transfer_ready", return_value=ready):
            return linker.prefetch([transfer])

    @staticmethod
    def _byte(key, layer):
        return (sum(key.encode()) * 7 + layer * 13) % 251 + 1

    def test_parallel_reads_land_the_bytes_serial_reads_land(self):
        state = threading.Lock()
        running, peak, threads = [0], [0], set()

        def read(keys, pointers, sizes):
            with state:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
                threads.add(threading.current_thread())
            for layer, (pointer, size) in enumerate(zip(pointers[0], sizes[0])):
                time.sleep(random.random() * 0.002)
                ctypes.memset(pointer, self._byte(keys[0], layer), size)
            with state:
                running[0] -= 1
            return [sum(sizes[0])]

        random.seed(0)
        serial, serial_buffers = linker_tests.TestMooncakePrefetch._linker(self, read)
        serial.load_mode = "owned"
        linker, buffers = self._linker(read, workers=4)
        for round_index in range(40):
            order = list(enumerate(self.PAGES))
            random.shuffle(order)
            keys = {page: f"r{round_index}p{page}" for page, _ in order}
            for buffer in (*buffers, *serial_buffers):
                buffer.zero_()
            futures = [
                self._read(linker, keys[page], indices) for page, indices in order
            ]
            assert all(future.result(timeout=5) for future in futures)
            for page, indices in order:
                assert self._read(serial, keys[page], indices).result(timeout=5)
            for layer in range(2):
                assert torch.equal(buffers[layer], serial_buffers[layer])
                assert bool(torch.all(buffers[layer] != 0))
        assert peak[0] >= 2
        assert threads & set(linker.read_workers)
        assert linker.load_thread not in threads - {serial.load_thread}

    def test_reset_waits_for_every_running_read(self):
        started, release = threading.Semaphore(0), threading.Event()

        def read(keys, pointers, sizes):
            started.release()
            assert release.wait(5)
            for pointer, size in zip(pointers[0], sizes[0]):
                ctypes.memset(pointer, 9, size)
            return [sum(sizes[0])]

        linker, buffers = self._linker(read, workers=2)
        self.addCleanup(release.set)
        futures = [self._read(linker, f"k{i}", self.PAGES[i]) for i in range(2)]
        assert started.acquire(timeout=5) and started.acquire(timeout=5)
        done = threading.Event()
        resetter = threading.Thread(target=lambda: (linker.reset(), done.set()))
        resetter.start()
        assert not done.wait(0.2)
        assert not any(torch.any(buffer) for buffer in buffers)
        release.set()
        assert done.wait(5)
        resetter.join(5)
        assert all(future.result(timeout=5) for future in futures)
        assert bool(torch.all(buffers[1][:4] == 9))

    def test_read_cancelled_while_queued_never_starts(self):
        started, release = threading.Event(), threading.Event()
        seen = []

        def read(keys, pointers, sizes):
            seen.append(keys[0])
            started.set()
            assert release.wait(5)
            return [sum(sizes[0])]

        linker, buffers = self._linker(read, workers=1)
        self.addCleanup(release.set)
        first = self._read(linker, "first", self.PAGES[0])
        assert started.wait(5)
        second = self._read(linker, "second", self.PAGES[1])
        assert second.cancel()
        release.set()
        assert first.result(timeout=5)
        linker.reset()
        assert len(seen) == 1 and "first" in seen[0]
        assert not torch.any(buffers[0][2:4])

    def _verifying(self, read, workers=2):
        linker, buffers = self._linker(read, workers=workers)
        linker.read_verify_bytes = 16
        linker._verify_lock = threading.Lock()
        linker.stats = {"verify_ok": 0, "verify_failed": 0, "verify_bytes": 0}
        linker.storage.store.register_buffer = lambda ptr, size: 0
        return linker, buffers

    def test_verify_passes_reads_that_match_a_second_read(self):
        def read(keys, pointers, sizes):
            for layer, (pointer, size) in enumerate(zip(pointers[0], sizes[0])):
                ctypes.memset(pointer, self._byte(keys[0], layer), size)
            return [sum(sizes[0])]

        linker, buffers = self._verifying(read)
        futures = [self._read(linker, f"k{i}", self.PAGES[i]) for i in range(4)]
        assert all(future.result(timeout=5) for future in futures)
        assert linker.stats["verify_ok"] == 4 and not linker.stats["verify_failed"]
        assert linker.stats["verify_bytes"] == 4 * 8
        assert bool(torch.all(buffers[0] != 0))

    def test_verify_fails_a_read_whose_bytes_differ_from_a_second_read(self):
        calls = []

        def read(keys, pointers, sizes):
            calls.append(keys[0])
            for pointer, size in zip(pointers[0], sizes[0]):
                # The first read of the object leaves one wrong byte behind.
                ctypes.memset(pointer, 5, size)
                if len(calls) == 1:
                    ctypes.memset(pointer, 6, 1)
            return [sum(sizes[0])]

        linker, _ = self._verifying(read, workers=1)
        assert not self._read(linker, "k", self.PAGES[0]).result(timeout=5)
        assert linker.stats["verify_failed"] == 1 and not linker.stats["verify_ok"]
        assert self._read(linker, "k", self.PAGES[1]).result(timeout=5)

    def test_injected_faults_refuse_fail_and_delay_reads(self):
        def read(keys, pointers, sizes):
            return [sum(sizes[0])]

        linker, _ = self._linker(read, workers=2)
        linker._verify_lock = threading.Lock()
        linker._fault_rng = random.Random(0)
        linker.stats = {"fault_refuse": 0, "fault_fail": 0, "fault_delay": 0}
        linker.read_faults = {"refuse": 1.0}
        assert self._read(linker, "k", self.PAGES[0]) is None
        linker.read_faults = {"fail": 1.0}
        assert not self._read(linker, "k", self.PAGES[0]).result(timeout=5)
        linker.read_faults = {"delay": 1.0, "delay_s": 0.05}
        started = time.perf_counter()
        assert self._read(linker, "k", self.PAGES[0]).result(timeout=5)
        assert time.perf_counter() - started >= 0.05
        assert linker.stats == {"fault_refuse": 1, "fault_fail": 1, "fault_delay": 1}
        linker.read_faults = {}
        assert self._read(linker, "k", self.PAGES[0]).result(timeout=5)

    def test_dead_reader_refuses_new_reads(self):
        linker, _ = self._linker(lambda *args: [0], workers=2)
        linker.read_queue.put(None)
        deadline = time.time() + 5
        while all(w.is_alive() for w in linker.read_workers) and time.time() < deadline:
            time.sleep(0.01)
        assert self._read(linker, "k", self.PAGES[0]) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
