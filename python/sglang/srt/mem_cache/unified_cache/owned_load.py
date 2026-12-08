"""Request-owned external loads: the ``owned`` linker load mode (proof of concept).

``prefetch`` reads a queued request's stored prefix into the shared tree, where
it is evictable again before the request runs. ``layer_wise`` keeps the loaded
KV private to the request but reads inside its forward. ``owned`` combines the
two: device memory is committed to a request before any byte is read for it,
the read runs on the backend's load thread outside any forward, lands in slots
only that request references, and joins the tree only after the request's
forward, exactly as a layer-wise tail does.

Per scheduling pass, before prefill admission:

* :meth:`OwnedLoads.poll` turns finished reads into ``ready`` loads (one MIN
  reduce over the loads in flight, so every rank of the attention group sees
  the same verdicts).
* :meth:`OwnedLoads.admit_loads` takes each waiting request's device/store
  split at that moment and issues its read iff

      free + evictable - ledger - running_need >= store_part + tail

  where ``ledger`` is the sum of the tails of every load in flight (loading or
  ready) and ``running_need`` what the chunked request still has to allocate.
  A refused request waits; the scan goes on past it (bounded), so small
  requests keep passes full.

At prefill admission ``ready`` requests go first. :meth:`OwnedLoads.adopt`
hands the loaded slots to the request (``prefix_len`` becomes device + loaded)
and the adder prices only its tail, which the ledger already reserved.

Nothing here is revocable: there is no hold, expiry, yield or ratio. A load
ends by being adopted, or by a failed read, a read timeout or the request
leaving; each of those frees the slots, the ledger entry and the prefix lock.

Every decision reads pool, tree or ledger state, which is identical on the
ranks of an attention group; asynchronous results and clocks enter only through
the reduces in :meth:`poll`, :meth:`_expire_gate_waits` and the lookup.
"""

from __future__ import annotations

import json
import logging
import time
import zlib
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, DecLockRefParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    ExternalLinkerLoadPhase,
    LinkerTransferPhase,
    TreeComponent,
)
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.session.streaming_session import is_virtual_node

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId

logger = logging.getLogger(__name__)

# Decode headroom a tail reserves, as the prefill adder clips it.
_TAIL_MAX_NEW_TOKENS = 4096
# A plain request that is never sent back to load admission.
_PLAIN_FINAL = -1


@dataclass
class _OwnedLoad:
    request: CacheRequestHandle
    # The loaded span is [start, end) of the prompt, page aligned.
    start: int
    end: int
    # What the request still allocates after the load: the ledger entry.
    tail: int
    anchor_node_id: NodeId
    anchor_lock: DecLockRefParams
    component_transfers: list[tuple[TreeComponent, PoolTransfer]]
    future: Future[bool] | None
    issued_at: float
    ready: bool = False
    # The result is not wanted; the slots are freed once the writer stopped.
    discard: bool = False
    # The request left; nothing to fall back to when the load ends.
    released: bool = False
    stop_reason: str = ""


class _Lookup(NamedTuple):
    """One store lookup of a request: pages [start, end) are restorable."""

    start: int
    end: int
    hashes: list[str]
    # When the store was asked (time.perf_counter()): its read leases date
    # from then.
    at: float = 0.0


class OwnedLoads:
    """State and steps of the ``owned`` load mode for one linker wrapper."""

    def __init__(self, wrapper: UnifiedCacheLinkerWrapper):
        self.wrapper = wrapper
        self.cache = wrapper.cache
        # Loads in flight, in issue order: loading, then ready until adopted.
        self.loads: dict[CacheRequestHandle, _OwnedLoad] = {}
        # Requests admission may take as they are, with the device prefix that
        # decision saw (or _PLAIN_FINAL).
        self.plain: dict[CacheRequestHandle, int] = {}
        # Requests with a store part that load admission has not issued yet:
        # why, and when the memory gate first refused them (None: never).
        self.waiting: dict[CacheRequestHandle, tuple[str, float | None]] = {}
        self.lookups: dict[CacheRequestHandle, _Lookup] = {}
        # Requests whose device-held prefix had its store leases renewed.
        self.renewed: set[CacheRequestHandle] = set()
        # Draft tail: the device prefix length each request was last checked at.
        self.tail_checked: dict[CacheRequestHandle, int] = {}
        # SGLANG_LINKER_OWNED_LOOKUP_LOG_SAMPLE: log every lookup and every
        # request that computes; prompt length per request for those lines.
        self.lookup_log_sample = envs.SGLANG_LINKER_OWNED_LOOKUP_LOG_SAMPLE.get()
        # SGLANG_LINKER_OWNED_RELOOKUP_AFTER_S: waiting requests whose store
        # answer the ranks agreed is old; they are asked about again.
        self.relookup_after_s = envs.SGLANG_LINKER_OWNED_RELOOKUP_AFTER_S.get()
        self.stale: set[CacheRequestHandle] = set()
        # Store part end of the answer a re-lookup replaced, per request.
        self.relooked: dict[CacheRequestHandle, int] = {}
        # SGLANG_LINKER_OWNED_FOLLOW_MAX_S: requests whose store answer is
        # growing, with the time they started to wait for it to stop.
        self.follow_max_s = envs.SGLANG_LINKER_OWNED_FOLLOW_MAX_S.get()
        self.following: dict[CacheRequestHandle, float] = {}
        self.prompt_len: dict[CacheRequestHandle, int] = {}
        # With the lookup log: when each request reached its stages, and what
        # its store calls cost on this thread ("Linker owned admit" line).
        self.timeline: dict[CacheRequestHandle, dict[str, float]] = {}
        # Linker option prefetch_async_lookup: the store is asked on the
        # linker's lookup thread; (future, device prefix it starts from, page
        # hashes, submit time) until every rank has its answer.
        self.async_lookup = bool(getattr(wrapper, "prefetch_async_lookup", False))
        self.pending_lookups: dict[
            CacheRequestHandle, tuple[Future, int, list[str], float]
        ] = {}
        # Arrival order; load admission serves requests in it.
        self.arrival: dict[CacheRequestHandle, int] = {}
        self._seq = 0
        # rid -> load adopted by the request in the admission pass under way.
        self.adopted: dict[str, CacheRequestHandle] = {}
        # rids whose loaded slots joined a batch; released after its forward.
        self.committed_rids: list[str] = []

        self.max_loading = envs.SGLANG_LINKER_OWNED_MAX_LOADING.get()
        if self.max_loading < 0:
            self.max_loading = getattr(wrapper.cache_linker, "read_threads", 1) + 1
        self.scan = max(1, envs.SGLANG_LINKER_OWNED_SCAN.get())
        self.max_lookups = max(1, envs.SGLANG_LINKER_OWNED_LOOKUPS_PER_PASS.get())
        self.gate_wait_s = envs.SGLANG_LINKER_OWNED_GATE_WAIT_S.get()
        # SGLANG_LINKER_OWNED_LATE_LOAD: requests that compute because the
        # gate wait ran out, with the time the gate first refused them. They
        # stay plain, so prefill admission takes them as before; load
        # admission offers each the gate again on every pass, without holding
        # anything for it, and one that fits loads instead of computing.
        self.late_load = envs.SGLANG_LINKER_OWNED_LATE_LOAD.get()
        self.late: dict[CacheRequestHandle, float] = {}
        # A load issued this long after its lookup asks the store again first,
        # so the leases its read relies on are fresh. Negative disables.
        self.reprobe_after_s = envs.SGLANG_LINKER_OWNED_REPROBE_AFTER_S.get()
        # Drain rule: the gate-refused request that has waited this long (the
        # earliest arrival among them) stops later arrivals from loading and
        # reserves its need against requests without a load, so the pool
        # empties towards it. Negative disables.
        self.drain_after_s = envs.SGLANG_LINKER_OWNED_DRAIN_AFTER_S.get()
        self.draining: Optional[CacheRequestHandle] = None
        self.drain_need = 0
        self.read_timeout_s = envs.SGLANG_LINKER_OWNED_READ_TIMEOUT_S.get()
        self.full_pass_tokens = envs.SGLANG_LINKER_OWNED_FULL_PASS_TOKENS.get()
        self.log_interval_s = envs.SGLANG_LINKER_OWNED_LOG_INTERVAL_S.get()
        self.counters: dict[str, int] = defaultdict(int)
        self._last_log = time.perf_counter()
        self._last_export = 0.0
        self._logged_counters: dict[str, int] = {}

    # ---- arrival and departure ----

    def enqueue(self, req: Req) -> None:
        """A request entered a queue; load admission sees it from the next pass."""
        request = req.cache_request_handle
        stale = {
            other
            for other in (*self.arrival, *self.loads)
            if other.rid == request.rid and other != request
        }
        for other in stale:
            self.release(other)
        if request in self.loads:
            return
        # A re-queued attempt is evaluated afresh.
        self.plain.pop(request, None)
        self.late.pop(request, None)
        self.waiting.pop(request, None)
        self.lookups.pop(request, None)
        if self.cache.disable:
            self.plain[request] = _PLAIN_FINAL
        if request not in self.arrival:
            self.arrival[request] = self._seq
            self._seq += 1
            if self.lookup_log_sample > 0:
                self.timeline[request] = {"arrived": time.perf_counter()}

    def release(self, request: CacheRequestHandle) -> None:
        """The request left (finished, aborted, or its attempt was abandoned)."""
        self._end_drain(request)
        self.renewed.discard(request)
        self.timeline.pop(request, None)
        self.stale.discard(request)
        self.relooked.pop(request, None)
        self.following.pop(request, None)
        self.tail_checked.pop(request, None)
        self.prompt_len.pop(request, None)
        lookup = self.pending_lookups.pop(request, None)
        if lookup is not None:
            # A lookup writes no device memory: nothing to wait for.
            lookup[0].cancel()
        self.arrival.pop(request, None)
        self.plain.pop(request, None)
        self.late.pop(request, None)
        self.waiting.pop(request, None)
        self.lookups.pop(request, None)
        if self.adopted.get(request.rid) == request:
            del self.adopted[request.rid]
            self.wrapper.private_load_indices.pop(request.rid, None)
        load = self.loads.get(request)
        if load is None:
            return
        load.released = True
        if load.ready:
            # No writer is left: free now, identically on every rank.
            self.counters["released_ready_tokens"] += load.end - load.start
            self._drop(request, "released")
            return
        # A read in flight keeps its slots until every rank stopped writing;
        # poll() frees them. Its reservation is not needed any more.
        load.discard = True
        load.stop_reason = load.stop_reason or "released"
        if load.future is not None:
            load.future.cancel()

    def clear(self) -> None:
        """Reset or close: the backend has quiesced every writer."""
        for request in list(self.loads):
            self.loads[request].released = True
            self._drop(request, "reset")
        self.plain.clear()
        self.late.clear()
        self.waiting.clear()
        self.draining = None
        self.drain_need = 0
        for future, _, _, _ in self.pending_lookups.values():
            future.cancel()
        self.pending_lookups.clear()
        self.renewed.clear()
        self.timeline.clear()
        self.stale.clear()
        self.relooked.clear()
        self.following.clear()
        self.tail_checked.clear()
        self.prompt_len.clear()
        self.lookups.clear()
        self.arrival.clear()
        self.adopted.clear()
        self.committed_rids.clear()

    # ---- gauges ----

    def ledger_tokens(self) -> int:
        """Tokens the loads in flight still have to allocate to finish."""
        return sum(load.tail for load in self.loads.values() if not load.discard)

    def size(self, pool: PoolName) -> int:
        """Device slots owned by loads that no request has taken into a batch."""
        return sum(
            len(transfer.device_indices)
            for load in self.loads.values()
            for _, transfer in load.component_transfers
            if transfer.name == pool and transfer.device_indices is not None
        )

    def busy(self) -> bool:
        return bool(self.loads) or bool(self.pending_lookups)

    def num_loading(self) -> int:
        return sum(1 for load in self.loads.values() if not load.ready)

    def num_ready(self) -> int:
        return sum(1 for load in self.loads.values() if load.ready)

    # ---- poll: reads that ended ----

    def poll(self) -> None:
        self._poll_lookups()
        pending = [(r, load) for r, load in self.loads.items() if not load.ready]
        if not pending:
            self._maybe_log()
            return
        now = time.perf_counter()
        progress, expired = [], []
        for _, load in pending:
            future = load.future
            done = future is None or future.done()
            landed = False
            try:
                if done and future is not None and not future.cancelled():
                    landed = future.result() is True
            except Exception:
                logger.warning("External linker owned load failed", exc_info=True)
            progress.append([done, landed and not load.discard])
            expired.append(now - load.issued_at > self.read_timeout_s)
        # The same loads in the same order on every rank, discarded ones
        # included: local cancellation never changes who joins the collective.
        verdicts = torch.tensor(progress, dtype=torch.int)
        self.cache._all_reduce_attn_groups(verdicts, torch.distributed.ReduceOp.MIN)
        timeouts = torch.tensor(expired, dtype=torch.int)
        self.cache._all_reduce_attn_groups(timeouts, torch.distributed.ReduceOp.MAX)
        for (request, load), (done, landed), timed_out in zip(
            pending, verdicts.tolist(), timeouts.tolist()
        ):
            if done and landed:
                load.ready = True
                self._mark(request, "landed")
                tokens = load.end - load.start
                self.counters["loads_landed"] += 1
                self.counters["loaded_tokens"] += tokens
                self.counters["read_ms"] += int((now - load.issued_at) * 1000)
                if self.wrapper.metrics is not None:
                    self.wrapper.metrics.increment_linker_load_tokens(tokens, "owned")
            elif done:
                reason = load.stop_reason or "read_failed"
                released = load.released
                self._drop(request, reason)
                if not released:
                    # The request computes what it could not load.
                    self.plain[request] = _PLAIN_FINAL
                    if self.wrapper.metrics is not None and reason == "read_failed":
                        self.wrapper.metrics.increment_linker_failures("load")
            elif timed_out and not load.discard:
                load.discard = True
                load.stop_reason = "read_timeout"
                if load.future is not None:
                    load.future.cancel()
        self._maybe_log()

    # ---- load admission ----

    def admit_loads(self, reqs: Iterable[Req], running_need: int = 0) -> None:
        """Issue the reads the memory gate admits, in arrival order."""
        if self.cache.disable:
            return
        if self.relookup_after_s >= 0:
            reqs = list(reqs)
            self._expire_lookups(reqs)
        candidates = [
            req
            for req in reqs
            if req.cache_request_handle in self.arrival
            and req.cache_request_handle not in self.loads
            and (
                req.cache_request_handle not in self.plain
                or req.cache_request_handle in self.late
            )
        ]
        if not candidates:
            return
        candidates.sort(key=lambda req: self.arrival[req.cache_request_handle])
        self._expire_gate_waits(candidates)
        capacity = getattr(self.cache.token_to_kv_pool_allocator, "size", None)
        loading = self.num_loading()
        lookups_left = self.max_lookups
        refused = 0
        closed = False
        for req in candidates:
            request = req.cache_request_handle
            if request in self.late:
                issued, lookups_left = self._admit_late(
                    req, lookups_left, loading, running_need
                )
                loading += issued
                continue
            if request in self.plain:
                continue
            plan, lookups_left = self._plan(req, lookups_left)
            if plan is None:
                continue
            start, hashes = plan
            end = start + len(hashes) * self.cache.page_size
            tail = self._tail(req, end)
            need = end - start + tail
            if capacity is not None and need > capacity:
                # No pool state admits it: it computes from its device prefix.
                self._set_plain(request, _PLAIN_FINAL, "oversize")
                continue
            if request in self.following:
                self._set_waiting(request, "follow")
                continue
            if (
                self.draining is not None
                and self.arrival[request] > self.arrival[self.draining]
            ):
                self._set_waiting(request, "drain")
                continue
            if closed:
                self._set_waiting(request, "scan_closed")
                continue
            if self.max_loading and loading >= self.max_loading:
                self._set_waiting(request, "load_cap")
                continue
            # The device prefix is locked before the room is read, so the
            # request's own prefix is not counted as room for its load; it
            # stays locked until the request runs or leaves.
            anchor_lock = self.cache.inc_lock_ref(req.last_node).to_dec_params()
            room = self.wrapper._kv_room() - self.ledger_tokens() - running_need
            if room < need:
                self.cache.dec_lock_ref(req.last_node, anchor_lock)
                if request == self.draining:
                    self.drain_need = need
                self._set_waiting(request, "gate")
                self.counters["gate_refusals"] += 1
                self._mark(request, "gate_refusals", 1.0)
                refused += 1
                closed = refused >= self.scan
                continue
            if self.reprobe_after_s >= 0:
                hashes = self._reprobe(req, start, hashes)
                if not hashes:
                    # The store dropped the head of the span while the request
                    # waited: nothing to read, it computes.
                    self.cache.dec_lock_ref(req.last_node, anchor_lock)
                    self._set_plain(request, start, "reprobe_empty")
                    continue
                end = start + len(hashes) * self.cache.page_size
                tail = self._tail(req, end)
            if self._issue(req, start, hashes, tail, anchor_lock):
                loading += 1

    def _admit_late(
        self, req: Req, lookups_left: int, loading: int, running_need: int
    ) -> tuple[bool, int]:
        """Offer the gate to a request that computes because its gate wait
        ran out. It holds no place: a refusal is not counted, closes no scan
        and reserves nothing, and the request stays plain, so prefill
        admission may still take it for compute in this pass. When it fits,
        the store is asked again (its lookup is as old as the wait, and the
        read leases with it) and the load is issued; the request then waits
        for its read like any other load. Returns (issued, lookups left)."""
        request = req.cache_request_handle
        plan, lookups_left = self._plan(req, lookups_left)
        if plan is None:
            if self.plain.get(request) != _PLAIN_FINAL:
                # The device took over the prefix, or the store has no part
                # of it any more: an ordinary plain request from here on.
                self.late.pop(request, None)
            return False, lookups_left
        start, hashes = plan
        end = start + len(hashes) * self.cache.page_size
        need = end - start + self._tail(req, end)
        if (
            self.draining is not None
            and self.arrival[request] > self.arrival[self.draining]
        ) or (self.max_loading and loading >= self.max_loading):
            return False, lookups_left
        anchor_lock = self.cache.inc_lock_ref(req.last_node).to_dec_params()
        room = self.wrapper._kv_room() - self.ledger_tokens() - running_need
        if room < need:
            self.cache.dec_lock_ref(req.last_node, anchor_lock)
            self.counters["late_load_refusals"] += 1
            return False, lookups_left
        hashes = self._reprobe(req, start, hashes, force=True)
        waited = time.perf_counter() - self.late.pop(request)
        if not hashes:
            # The store dropped the head of the span while the request waited.
            self.cache.dec_lock_ref(req.last_node, anchor_lock)
            self.counters["late_load_store_lost"] += 1
            return False, lookups_left
        end = start + len(hashes) * self.cache.page_size
        if not self._issue(req, start, hashes, self._tail(req, end), anchor_lock):
            return False, lookups_left
        del self.plain[request]
        self.counters["late_loads"] += 1
        self.counters["late_load_tokens"] += end - start
        self.counters["late_load_wait_ms"] += int(waited * 1000)
        if self.lookup_log_sample > 0:
            logger.info(
                "Linker owned late load: rid=%s prompt=%d device=%d store=%d "
                "gate_wait_s=%.1f",
                request.rid,
                self.prompt_len.get(request, -1),
                start,
                end - start,
                waited,
            )
        return True, lookups_left

    def _mark(self, request: CacheRequestHandle, stage: str, add: float = 0.0) -> None:
        """Lookup log: the first time ``request`` reached ``stage``, or, with
        ``add``, seconds added to a per-request total."""
        line = self.timeline.get(request)
        if line is None:
            return
        if add:
            line[stage] = line.get(stage, 0.0) + add
        else:
            line.setdefault(stage, time.perf_counter())

    def _expire_lookups(self, reqs: Sequence[Req]) -> None:
        """Mark the waiting requests whose store answer is older than
        ``relookup_after_s``; requests that were going to compute with no
        store part go back to planning. Whether an answer is old is a clock
        reading, so the ranks agree on it (one collective per pass)."""
        waiting = [
            req.cache_request_handle
            for req in reqs
            if req.cache_request_handle in self.lookups
            and req.cache_request_handle not in self.loads
            and req.cache_request_handle not in self.pending_lookups
            and self.plain.get(req.cache_request_handle) != _PLAIN_FINAL
        ]
        if not waiting:
            return
        now = time.perf_counter()
        # Per request: its answer is old, and its wait for a growing answer
        # has lasted long enough.
        old = torch.tensor(
            [now - self.lookups[r].at > self.relookup_after_s for r in waiting]
            + [now - self.following.get(r, now) > self.follow_max_s for r in waiting],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(old, torch.distributed.ReduceOp.MAX)
        flags = old.tolist()
        for request, over in zip(waiting, flags[len(waiting) :]):
            if over and self.following.pop(request, None) is not None:
                self.counters["follows_timed_out"] += 1
        for request, is_old in zip(waiting, flags[: len(waiting)]):
            if not is_old:
                continue
            memo = self.lookups[request]
            if request in self.plain:
                if memo.end > memo.start:
                    # Plain for another reason than an empty store answer.
                    continue
                del self.plain[request]
            self.stale.add(request)

    def _plan(
        self, req: Req, lookups_left: int
    ) -> tuple[Optional[tuple[int, list[str]]], int]:
        """The store part of ``req`` beyond its device prefix now: (start, page
        hashes), or None when it has none or is not looked up in this pass."""
        cache = self.cache
        request = req.cache_request_handle
        req.init_next_round_input(cache, cow_mamba=False)
        start = req.prefix_len
        if self.lookup_log_sample > 0:
            self.prompt_len[request] = len(req.full_untruncated_fill_ids)
            self._mark(request, "planned")
        if is_virtual_node(req.last_node) or req.positional_embed_overrides is not None:
            self._set_plain(request, _PLAIN_FINAL, "unsupported")
            return None, lookups_left
        page = cache.page_size
        if (
            self.wrapper.draft_tail is not None
            and self.tail_checked.get(request, -1) < start
        ):
            # The device prefix must carry the draft KV of the request's last
            # window. A page read without it caps the prefix there, on every
            # rank alike; the cap holds for the request's later matches too,
            # and the request computes from there. Checked again only when
            # the prefix has grown.
            self.tail_checked[request] = start
            cap = self.wrapper.draft_tail_device_cap(req, start)
            agreed = torch.tensor([start if cap is None else cap], dtype=torch.int)
            cache._all_reduce_attn_groups(agreed, torch.distributed.ReduceOp.MIN)
            if agreed.item() < start:
                req.draft_tail_prefix_cap = int(agreed.item())
                self.counters["draft_tail_device_caps"] += 1
                self.counters["draft_tail_capped_tokens"] += start - agreed.item()
                req.init_next_round_input(cache, cow_mamba=False)
                start = req.prefix_len
        key = RadixKey(
            req.full_untruncated_fill_ids,
            extra_key=req.extra_key,
            cache_salt=req.cache_salt,
            is_bigram=cache.tree_core.is_eagle,
            limit=req._compute_max_prefix_len(len(req.full_untruncated_fill_ids)),
        ).page_aligned(page)
        if start >= page and request not in self.renewed:
            # The store is never asked about pages the device holds, so their
            # leases age while the conversation is served from the device and
            # the store drops the head of its chain. With the linker option
            # renew_prefix_on_lookup each request renews them once, device
            # hits included.
            self.renewed.add(request)
            began = time.perf_counter()
            self.wrapper._renew_device_prefix(req, start // page)
            self._mark(request, "renew_s", time.perf_counter() - began)
        if start % page or len(key) <= start:
            self._set_plain(request, start, "device_hit")
            return None, lookups_left
        memo = self.lookups.get(request)
        if memo is not None and request in self.stale:
            if request in self.pending_lookups or lookups_left <= 0:
                # Asked again already, or no lookup left in this pass: the
                # request goes on with the answer it has.
                pass
            else:
                self.stale.discard(request)
                self.counters["relookups"] += 1
                self.relooked[request] = memo.end
                memo = None
        if memo is None or start < memo.start:
            # First look, or the device prefix shrank below what the last
            # lookup covered: the split is taken again from where it is now.
            if request in self.pending_lookups:
                return None, lookups_left
            if lookups_left <= 0:
                self.counters["lookups_deferred"] += 1
                return None, lookups_left
            lookups_left -= 1
            memo = self._lookup(req, key, start)
            if memo is None:
                # Asked on the lookup thread; poll() brings the answer.
                return None, lookups_left
            self.lookups[request] = memo
        if memo.end <= start:
            self._set_plain(request, start, "no_store_part")
            return None, lookups_left
        return (start, memo.hashes[(start - memo.start) // page :]), lookups_left

    def _lookup(self, req: Req, key: RadixKey, start: int) -> Optional[_Lookup]:
        """The store's answer for ``req`` beyond ``start``; None when it was
        asked asynchronously and has not answered yet."""
        cache, wrapper = self.cache, self.wrapper
        page = cache.page_size
        last_hash = cache.get_last_hash_value(req.last_node)
        if start and last_hash is None:
            return _Lookup(start, start, [], time.perf_counter())
        hashes = get_storage_hash_str(key[start:], last_hash, page_size=page)
        lookups = [
            c.build_external_linker_transfer(LinkerTransferPhase.LOOKUP, None, hashes)
            for c in wrapper._components
        ]
        if any(t is None for t in lookups):
            return _Lookup(start, start, [], time.perf_counter())
        wrapper.set_draft_tail(lookups, req, start)
        if self.async_lookup:
            future = None
            try:
                future = wrapper.cache_linker.submit_lookup(req.rid, lookups)
            except Exception:
                logger.warning("External linker owned lookup failed", exc_info=True)
                if wrapper.metrics is not None:
                    wrapper.metrics.increment_linker_failures("lookup")
            accepted = torch.tensor([future is not None], dtype=torch.int)
            cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
            if not accepted.item():
                if future is not None:
                    future.cancel()
                return _Lookup(start, start, [], time.perf_counter())
            self.pending_lookups[req.cache_request_handle] = (
                future,
                start,
                list(hashes),
                time.perf_counter(),
            )
            return None
        began = time.perf_counter()
        try:
            restorable = wrapper.cache_linker.lookup(req.rid, lookups)
        except Exception:
            logger.warning("External linker owned lookup failed", exc_info=True)
            if wrapper.metrics is not None:
                wrapper.metrics.increment_linker_failures("lookup")
            restorable = []
        self._mark(req.cache_request_handle, "lookup_s", time.perf_counter() - began)
        return self._agreed_lookup(
            start, list(hashes), restorable, req.cache_request_handle, "sync"
        )

    def _reprobe(
        self, req: Req, start: int, hashes: list[str], force: bool = False
    ) -> list[str]:
        """The pages of ``hashes`` the store still has, asked again when the
        request's lookup is older than ``reprobe_after_s``. A store that may
        evict leased objects (the lease only orders them) can drop a span
        between the lookup and a read that waited for memory or a reader;
        asking again renews the leases right before the read. Whether a
        lookup is old is a clock reading, so the ranks agree on it first;
        ``force`` asks whatever the clock says (every rank passes the same)."""
        request = req.cache_request_handle
        if not force:
            memo = self.lookups.get(request)
            asked_at = memo.at if memo is not None else 0.0
            stale = torch.tensor(
                [time.perf_counter() - asked_at > self.reprobe_after_s],
                dtype=torch.int,
            )
            self.cache._all_reduce_attn_groups(stale, torch.distributed.ReduceOp.MAX)
            if not stale.item():
                return hashes
        wrapper = self.wrapper
        lookups = [
            c.build_external_linker_transfer(LinkerTransferPhase.LOOKUP, None, hashes)
            for c in wrapper._components
        ]
        restorable: list[int] = []
        if not any(t is None for t in lookups):
            wrapper.set_draft_tail(lookups, req, start)
            try:
                restorable = wrapper.cache_linker.lookup(req.rid, lookups)
            except Exception:
                logger.warning("External linker owned re-probe failed", exc_info=True)
                if wrapper.metrics is not None:
                    wrapper.metrics.increment_linker_failures("lookup")
        fresh = self._agreed_lookup(start, list(hashes), restorable, request, "reprobe")
        self.lookups[request] = fresh
        self.counters["reprobes"] += 1
        lost = len(hashes) - len(fresh.hashes)
        if lost:
            self.counters["reprobe_shrunk"] += 1
            self.counters["reprobe_lost_pages"] += lost
        return fresh.hashes

    def _agreed_lookup(
        self,
        start: int,
        hashes: list[str],
        restorable: list[int],
        request: Optional[CacheRequestHandle] = None,
        how: str = "",
    ) -> _Lookup:
        """Intersect this rank's answer with its peers' (a collective)."""
        page = self.cache.page_size
        pages = self.wrapper._sync_restorable_prefix(
            restorable, num_pages=len(hashes), device_hit_pages=0
        )
        self.wrapper._record_lookup(len(hashes) * page, pages * page)
        self.counters["lookups"] += 1
        if request is not None:
            self._mark(request, "looked")
            self._mark(request, "lookups", 1.0)
        before = self.relooked.pop(request, None) if request is not None else None
        if before is not None:
            gained = start + pages * page - max(before, start)
            if gained > 0:
                self.counters["relookup_longer"] += 1
                self.counters["relookup_gained_tokens"] += gained
                if self.follow_max_s > 0 and pages < len(hashes):
                    # Someone is writing this prompt: wait for the rest.
                    if request not in self.following:
                        self.counters["follows"] += 1
                    self.following.setdefault(request, time.perf_counter())
                else:
                    self.following.pop(request, None)
            else:
                # The answer stopped growing: read what there is.
                self.following.pop(request, None)
                if gained < 0:
                    self.counters["relookup_shorter"] += 1
        if self.lookup_log_sample > 0 and request is not None:
            # The shallowest sampled pages on each side of the hit: the store's
            # key events of those pages say what became of the chain.
            sampled = [
                (i, h)
                for i, h in enumerate(hashes)
                if zlib.crc32(h.encode()) % self.lookup_log_sample == 0
            ]
            logger.info(
                "Linker owned lookup: rid=%s how=%s lookup_ms=%.1f prompt=%d device=%d "
                "asked=%d hit=%d rank_hit=%d first_asked=%s first_missing=%s "
                "sampled_hit=%s sampled_missing=%s",
                request.rid,
                how,
                self.timeline.get(request, {}).get("lookup_s", 0.0) * 1e3,
                self.prompt_len.get(request, -1),
                start,
                len(hashes),
                pages,
                max(restorable or [0]),
                hashes[0] if hashes else "-",
                hashes[pages] if pages < len(hashes) else "-",
                ",".join([f"{i}:{h}" for i, h in sampled if i < pages][-2:]) or "-",
                ",".join([f"{i}:{h}" for i, h in sampled if i >= pages][:4]) or "-",
            )
        return _Lookup(start, start + pages * page, hashes[:pages], time.perf_counter())

    def _poll_lookups(self) -> None:
        """Take the answers every rank has. The pending lookups and their
        order are rank-identical; a rank's own progress enters only through
        the two reduces."""
        if not self.pending_lookups:
            return
        pending = list(self.pending_lookups.items())
        now = time.perf_counter()
        done = torch.tensor(
            [future.done() for _, (future, _, _, _) in pending], dtype=torch.int
        )
        self.cache._all_reduce_attn_groups(done, torch.distributed.ReduceOp.MIN)
        late = torch.tensor(
            [now - asked > self.read_timeout_s for _, (_, _, _, asked) in pending],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(late, torch.distributed.ReduceOp.MAX)
        for (request, (future, start, hashes, _)), is_done, is_late in zip(
            pending, done.tolist(), late.tolist()
        ):
            if not is_done and not is_late:
                continue
            del self.pending_lookups[request]
            restorable: list[int] = []
            if is_done:
                try:
                    if not future.cancelled():
                        restorable = future.result()
                except Exception:
                    logger.warning("External linker owned lookup failed", exc_info=True)
                    if self.wrapper.metrics is not None:
                        self.wrapper.metrics.increment_linker_failures("lookup")
            else:
                # Some rank has no answer in time: every rank computes.
                future.cancel()
                self.counters["lookups_timed_out"] += 1
            self.lookups[request] = self._agreed_lookup(
                start, hashes, restorable, request, "async" if is_done else "timeout"
            )

    def _tail(self, req: Req, end: int) -> int:
        page = self.cache.page_size
        prompt = len(req.full_untruncated_fill_ids)
        max_new = min(req.sampling_params.max_new_tokens or 0, _TAIL_MAX_NEW_TOKENS)
        return max(0, prompt - end) + max_new + 2 * page

    def _issue(
        self,
        req: Req,
        start: int,
        hashes: list[str],
        tail: int,
        anchor_lock: DecLockRefParams,
    ) -> bool:
        cache, wrapper = self.cache, self.wrapper
        request = req.cache_request_handle
        page = cache.page_size
        end = start + len(hashes) * page
        load = _OwnedLoad(
            request,
            start,
            end,
            tail,
            req.last_node,
            anchor_lock,
            [],
            None,
            time.perf_counter(),
        )
        try:
            for component in wrapper._components:
                transfer = component.build_external_linker_transfer(
                    LinkerTransferPhase.LOAD, None, hashes
                )
                if transfer is None:
                    break
                load.component_transfers.append((component, transfer))
            if len(load.component_transfers) == len(wrapper._components):
                transfers = [t for _, t in load.component_transfers]
                first = wrapper.set_draft_tail(transfers, req, start)
                if wrapper.draft_tail is not None:
                    kv = next(t for t in transfers if t.name == PoolName.KV)
                    wrapper.draft_tail.mark_loaded(
                        wrapper._kv_pages(kv.device_indices), first
                    )
                load.future = wrapper.cache_linker.prefetch(
                    [t for _, t in load.component_transfers]
                )
        except Exception:
            logger.warning("External linker owned submission failed", exc_info=True)
        accepted = torch.tensor([load.future is not None], dtype=torch.int)
        cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
        self.loads[request] = load
        if not accepted.item():
            if load.future is not None:
                # A peer refused: this rank's read ends through poll().
                load.discard = True
                load.stop_reason = "submit_refused"
                load.future.cancel()
            else:
                self._drop(request, "submit_refused")
                self.plain[request] = _PLAIN_FINAL
            return False
        self._end_drain(request)
        self.waiting.pop(request, None)
        self._mark(request, "issued")
        self.counters["loads_admitted"] += 1
        self.counters["admitted_tokens"] += end - start
        return True

    def _expire_gate_waits(self, candidates: Sequence[Req]) -> None:
        """A request the memory gate has refused for ``gate_wait_s`` computes
        instead (no drain rule in this proof of concept). One MAX reduce over
        the gate-refused requests, which are the same on every rank."""
        gated = [
            req.cache_request_handle
            for req in candidates
            if self.waiting.get(req.cache_request_handle, ("", None))[1] is not None
        ]
        if not gated:
            return
        now = time.perf_counter()
        waited = [now - self.waiting[r][1] for r in gated]
        # One row per request: [gave up waiting, due to drain the pool].
        flags = torch.tensor(
            [
                [wait > self.gate_wait_s, 0 <= self.drain_after_s < wait]
                for wait in waited
            ],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(flags, torch.distributed.ReduceOp.MAX)
        for request, (timed_out, drain_due) in zip(gated, flags.tolist()):
            if timed_out:
                since = self.waiting[request][1]
                self._set_plain(request, _PLAIN_FINAL, "gate_timeout")
                if self.late_load:
                    self.late[request] = since
            elif drain_due and self.draining is None:
                # `gated` is in arrival order: the earliest due request drains.
                self.draining = request
                self.drain_need = 0
                self.counters["drains_started"] += 1

    def drain_reserve(self) -> int:
        """Tokens the draining request waits for; 0 when no request drains."""
        return self.drain_need if self.draining is not None else 0

    def _end_drain(self, request: CacheRequestHandle) -> None:
        if request == self.draining:
            self.draining = None
            self.drain_need = 0

    def _set_plain(self, request: CacheRequestHandle, start: int, reason: str) -> None:
        self._end_drain(request)
        self.waiting.pop(request, None)
        self.plain[request] = start
        self.counters[f"plain_{reason}"] += 1
        if self.lookup_log_sample > 0:
            logger.info(
                "Linker owned plain: rid=%s prompt=%d device=%d reason=%s",
                request.rid,
                self.prompt_len.get(request, -1),
                start,
                reason,
            )

    def _set_waiting(self, request: CacheRequestHandle, reason: str) -> None:
        previous = self.waiting.get(request)
        since = previous[1] if previous is not None else None
        if reason == "gate" and since is None:
            since = time.perf_counter()
            self.counters["gate_refused_requests"] += 1
        self.waiting[request] = (reason, since)

    def _drop(self, request: CacheRequestHandle, reason: str) -> None:
        """Free a load's slots, ledger entry and prefix lock. Only called when
        no writer can touch the slots any more."""
        load = self.loads.pop(request)
        assert load.future is None or load.future.done()
        try:
            self.wrapper._update_load(
                ExternalLinkerLoadPhase.ABORT, None, load.component_transfers, load.end
            )
        finally:
            self.cache.dec_lock_ref(load.anchor_node_id, load.anchor_lock)
        self.counters[f"dropped_{reason}"] += 1

    # ---- prefill admission ----

    def admissible(self, request: CacheRequestHandle) -> bool:
        """Whether prefill admission may consider the request in this pass."""
        load = self.loads.get(request)
        if load is not None:
            return load.ready and not load.discard
        return request in self.plain or request not in self.arrival

    def is_ready(self, request: CacheRequestHandle) -> bool:
        load = self.loads.get(request)
        return load is not None and load.ready and not load.discard

    def ready_end(self, request: CacheRequestHandle) -> int:
        """Absolute end of the request's landed load, or 0 without one."""
        load = self.loads.get(request)
        return load.end if load is not None and load.ready and not load.discard else 0

    def ready_first(self, candidates: Iterable[Req]) -> list[Req]:
        """Requests whose load has landed, in landing order, then the rest."""
        candidates = list(candidates)
        order = {request: i for i, request in enumerate(self.loads)}
        ready = [r for r in candidates if self.is_ready(r.cache_request_handle)]
        ready.sort(key=lambda r: order[r.cache_request_handle])
        taken = {id(r) for r in ready}
        return ready + [r for r in candidates if id(r) not in taken]

    def plain_prefix_kept(self, req: Req) -> bool:
        """False when a plain request lost device prefix while it queued: it
        goes back to load admission, which looks the store up from there."""
        request = req.cache_request_handle
        start = self.plain.get(request)
        if start is None or start == _PLAIN_FINAL or req.prefix_len >= start:
            return True
        del self.plain[request]
        self.counters["plain_prefix_shrunk"] += 1
        self.counters["plain_prefix_shrunk_tokens"] += start - req.prefix_len
        return False

    def adopt(self, req: Req) -> Optional[int]:
        """Hand a landed load to ``req``, whose match just ran: its prefix
        becomes device + loaded. Returns the tail the ledger holds for it, or
        None when it has no load to take."""
        request = req.cache_request_handle
        load = self.loads.get(request)
        if load is None or not load.ready or load.discard:
            return None
        cache, wrapper = self.cache, self.wrapper
        page = cache.page_size
        device_len = req.prefix_len
        if device_len < load.start:
            # Unreachable while the anchor is locked; counted, never hidden.
            self.counters["lost_tokens"] += load.end - load.start
            self._drop(request, "anchor_lost")
            self.plain[request] = _PLAIN_FINAL
            return None
        if device_len >= load.end or (device_len - load.start) % page:
            # Another request published this span meanwhile: nothing to compute.
            self.counters["superseded_tokens"] += load.end - load.start
            self._drop(request, "superseded")
            self.plain[request] = _PLAIN_FINAL
            return None
        if device_len > load.start:
            self._trim_front(load, device_len)
        transfers = load.component_transfers
        wrapper._update_load(ExternalLinkerLoadPhase.PREPARE, req, transfers, load.end)
        for window in wrapper._skipped_windows:
            name = window.window_sub_pool
            req.kv.set_evicted_seqlen(
                name, max(req.kv.get_evicted_seqlen(name), load.end)
            )
        if (
            req.swa_branching_seqlen is not None
            and req.swa_branching_seqlen <= load.end
        ):
            req.swa_branching_seqlen = None
        full = transfers[0][1]
        assert full.name == PoolName.KV
        wrapper.private_load_indices[req.rid] = full.device_indices
        req.prefix_len = load.end
        req.storage_hit_length = load.end - load.start
        req.storage_hit_start = load.start
        self.adopted[req.rid] = request
        return load.tail

    def _trim_front(self, load: _OwnedLoad, device_len: int) -> None:
        """The device prefix grew into the loaded span: give those slots back."""
        page = self.cache.page_size
        dropped = device_len - load.start
        kept_pages = (load.end - device_len) // page
        trimmed = []
        for component, transfer in load.component_transfers:
            if transfer.name == PoolName.KV:
                cut_keys = dropped // page
            elif any(component is window for window in self.wrapper._windows):
                cut_keys = max(0, len(transfer.keys) - kept_pages)
            else:
                cut_keys = 0
            if cut_keys:
                cut = cut_keys * page
                storage, sub_pool = component.storage_and_sub_pool()
                storage.release_taken(sub_pool, transfer.device_indices[:cut])
                transfer = replace(
                    transfer,
                    keys=transfer.keys[cut_keys:],
                    device_indices=transfer.device_indices[cut:],
                )
            trimmed.append((component, transfer))
        load.component_transfers = trimmed
        load.start = device_len
        self.counters["superseded_tokens"] += dropped

    def unadopt(self, req: Req) -> None:
        """Admission did not take the request in this pass; its load stays."""
        request = self.adopted.pop(req.rid, None)
        if request is None:
            return
        self.wrapper.private_load_indices.pop(req.rid, None)
        load = self.loads[request]
        req.prefix_len = load.start
        req.storage_hit_length = 0
        req.storage_hit_start = None
        self.counters["ready_not_admitted"] += 1

    def commit(self, req: Req) -> None:
        """Admission took the request into a batch."""
        request = req.cache_request_handle
        self.arrival.pop(request, None)
        self.lookups.pop(request, None)
        self.waiting.pop(request, None)
        was_plain = self.plain.pop(request, None) is not None
        if self.late.pop(request, None) is not None:
            # Prefill admission took it first: it computes its store part.
            self.counters["late_load_computed"] += 1
        if was_plain:
            self.counters["plain_admitted"] += 1
        line = self.timeline.pop(request, None)
        if line is not None:
            # Seconds from arrival to each stage the request went through, and
            # what its own store calls cost on the scheduler thread.
            now, t0 = time.perf_counter(), line["arrived"]
            load = self.loads.get(request) if req.rid in self.adopted else None

            def since(stage: str) -> str:
                return f"{line[stage] - t0:.3f}" if stage in line else "-"

            logger.info(
                "Linker owned admit: rid=%s room=%s prompt=%d device=%d store=%d "
                "path=%s planned=%s looked=%s issued=%s landed=%s admitted=%.3f "
                "lookups=%d lookup_ms=%.1f renew_ms=%.1f gate_refusals=%d",
                req.rid,
                getattr(req, "bootstrap_room", None),
                self.prompt_len.get(request, len(req.full_untruncated_fill_ids)),
                load.start if load is not None else req.prefix_len,
                load.end - load.start if load is not None else 0,
                "load" if load is not None else ("plain" if was_plain else "other"),
                since("planned"),
                since("looked"),
                since("issued"),
                since("landed"),
                now - t0,
                int(line.get("lookups", 0)),
                line.get("lookup_s", 0.0) * 1e3,
                line.get("renew_s", 0.0) * 1e3,
                int(line.get("gate_refusals", 0)),
            )
        if self.adopted.pop(req.rid, None) is None:
            return
        # The slots are the request's own KV from here on. Its admission lock
        # covers the device prefix, so the anchor lock can go.
        load = self.loads.pop(request)
        self.cache.dec_lock_ref(load.anchor_node_id, load.anchor_lock)
        self.committed_rids.append(req.rid)
        self.counters["loads_adopted"] += 1
        self.counters["adopted_tokens"] += load.end - load.start
        self.counters["ready_wait_ms"] += int(
            (time.perf_counter() - load.issued_at) * 1000
        )

    def take_committed_rids(self) -> list[str]:
        rids, self.committed_rids = self.committed_rids, []
        return rids

    # ---- pass fill ----

    def pending_reason(self, request: CacheRequestHandle) -> str:
        """Why prefill admission may not take ``request`` yet, as a pass-fill
        reason (`sglang:prefill_pass_underfill_total`)."""
        if request in self.loads:
            return "loading"
        reason = self.waiting.get(request, ("", None))[0]
        if reason in ("load_cap", "drain"):
            return reason
        return "load_gate" if reason else "lookup_pending"

    def waiting_reason(self, waiting_queue: Iterable[Req]) -> str:
        """Why the requests left in the queue are not admissible, by priority."""
        seen = set()
        for req in waiting_queue:
            request = req.cache_request_handle
            load = self.loads.get(request)
            if load is not None:
                seen.add("ready_left" if load.ready else "loading")
            elif request in self.waiting:
                reason = self.waiting[request][0]
                seen.add(reason if reason in ("load_cap", "drain") else "load_gate")
            elif request in self.plain or request not in self.arrival:
                seen.add("plain_left")
            else:
                seen.add("lookup_pending")
        for reason in (
            "loading",
            "load_gate",
            "drain",
            "load_cap",
            "lookup_pending",
            "ready_left",
            "plain_left",
        ):
            if reason in seen:
                return reason
        return "queue_empty"

    def note_pass(
        self, new_tokens: int, reason: Optional[str], budget: Optional[int] = None
    ) -> None:
        """One forward pass was built with ``new_tokens`` prompt tokens of a
        chunk budget ``budget``; ``reason`` says why not more while requests
        waited (None: none did). Counted twice: below the fixed threshold
        (``underfill_*``) and below the pass's own budget (``notfull_*``)."""
        counters = self.counters
        reason = reason or "queue_empty"
        counters["passes"] += 1
        counters["pass_tokens"] += new_tokens
        counters[f"pass_tokens_ge_{min(new_tokens // 2000, 8) * 2000}"] += 1
        if new_tokens >= self.full_pass_tokens:
            counters["passes_full"] += 1
        else:
            counters[f"underfill_{reason}"] += 1
        if budget:
            counters["pass_budget_tokens"] += budget
            if new_tokens < 0.97 * budget:
                counters[f"notfull_{reason}"] += 1

    def state(self) -> dict[str, int]:
        waiting = defaultdict(int)
        for reason, _ in self.waiting.values():
            waiting[reason] += 1
        return {
            "ledger_tokens": self.ledger_tokens(),
            "loading": self.num_loading(),
            "ready": self.num_ready(),
            "owned_tokens": self.size(PoolName.KV),
            "waiting_gate": waiting["gate"],
            "waiting_cap": waiting["load_cap"] + waiting["scan_closed"],
            "waiting_drain": waiting["drain"],
            "plain": len(self.plain),
            "waiting_late": len(self.late),
            "known": len(self.arrival),
            **dict(sorted(self.counters.items())),
            # Device-held prefixes renewed in the store, and how much of them
            # the store no longer had.
            **{f"renew_{k}": v for k, v in sorted(self.wrapper.renew_stats.items())},
            **self._draft_tail_state(),
        }

    def _draft_tail_state(self) -> dict[str, int]:
        tail = self.wrapper.draft_tail
        if tail is None:
            return {}
        return {
            "draft_tail_pages_without_draft": len(tail.missing),
            **{f"draft_tail_{k}": v for k, v in sorted(tail.stats.items())},
        }

    def _maybe_log(self) -> None:
        now = time.perf_counter()
        metrics = self.wrapper.metrics
        if metrics is not None and now - self._last_export >= 1.0:
            self._last_export = now
            metrics.set_linker_owned_state(self.state())
        if now - self._last_log < self.log_interval_s:
            return
        self._last_log = now
        counters = dict(self.counters)
        if counters == self._logged_counters and not self.loads:
            return
        self._logged_counters = counters
        logger.info("Linker owned state: %s", json.dumps(self.state()))
