"""Direct L3 support for :class:`UnifiedRadixCache`.

Links the cache's device pools straight to an external KV store, with no host
tier in between. The transport contract and tree-side wrapper live here, while
each backend owns its device-pool layout and physical I/O.

* :class:`UnifiedCacheLinker` -- the transport interface a backend implements.
* :class:`UnifiedCacheLinkerWrapper` -- the tree-side flow that drives it. The
  cache owns one as a plain attribute, keeping the whole external-cache path out
  of the main tree file.

The tree only needs a handful of guarded hooks:

* ``match_prefix``      -> :meth:`UnifiedCacheLinkerWrapper.match`
* ``_prefetch_kvcache`` -> full-layer device prefetch before admission
* ``init_load_back``    -> :meth:`UnifiedCacheLinkerWrapper.load_back`
* ``check_hicache_events`` -> full-layer prefetch publication before admission
* ``BackupKV`` actions  -> :meth:`UnifiedCacheLinkerWrapper.offload_nodes`

A layer-wise load lands in device slots private to the loading request and joins the tree
only when that request inserts it like any computed KV. A failed load therefore
reaches nothing but its own requests, which the scheduler aborts.
Prefetch publishes complete KV before admission and recomputes failed reads.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefParams,
    InsertParams,
    MatchResult,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    ComponentType,
    ExternalLinkerLoadPhase,
    LinkerTransferPhase,
    TreeComponent,
)
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.session.streaming_session import is_virtual_node
from sglang.srt.utils import get_device_module

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)
device_module = get_device_module()

# The token and state components the linker stores, besides the tree's window
# slots (which it finds by family, whatever ids the tree gives them).
_EXTERNAL_LINKER_SUPPORTED_COMPONENTS = frozenset(
    {
        ComponentType.FULL,
        ComponentType.MAMBA,
    }
)


class LayerWiseLoadCounter:
    """CPU completion counter compatible with KV pools' layer wait hook.

    A failed layer does not raise into the forward that waits on it: the
    forward runs on whatever the slots hold, and :meth:`finish` reports the
    failure afterwards so the scheduler can abort the loading requests before
    their output is used.
    """

    def __init__(
        self,
        num_layers: int,
        on_layer_ready: Optional[Callable[[int, int], None]] = None,
    ):
        self.num_layers = num_layers
        self.on_layer_ready = on_layer_ready
        self.producer_index = -1
        self.consumer_index = -1
        self.futures: dict[int, list[Future]] = {}
        # Seconds the consumer spent blocked on unfinished layers, per batch.
        self.blocked_seconds: dict[int, float] = {}

    def update_producer(self) -> int:
        self.producer_index += 1
        self.futures[self.producer_index] = [Future() for _ in range(self.num_layers)]
        return self.producer_index

    def set_consumer(self, index: int) -> None:
        self.consumer_index = index

    def complete(self, index: int, layer: int) -> None:
        self.futures[index][layer].set_result(None)

    def fail(self, index: int, error: BaseException) -> None:
        for future in self.futures.get(index, ()):
            if not future.done():
                future.set_exception(error)

    def wait_until(self, threshold: int) -> None:
        index = self.consumer_index
        futures = self.futures.get(index)
        if futures is None:
            return
        # Blocks until the layer resolves; a failure is reported by finish().
        future = futures[threshold]
        if future.done():
            future.exception()
        else:
            start = time.perf_counter()
            future.exception()
            self.blocked_seconds[index] = (
                self.blocked_seconds.get(index, 0.0) + time.perf_counter() - start
            )
        # Runs on failure too: an MLA dedup source must still issue the layer
        # broadcast its peers are waiting for.
        if self.on_layer_ready is not None:
            self.on_layer_ready(index, threshold)

    def finish(self, index: int) -> bool:
        """Wait for every layer of batch ``index``; True when all of them landed."""
        futures = self.futures.get(index)
        if futures is None:
            return True
        # Wait before dropping the entry: the load thread still completes the
        # layers the forward never waited on through it.
        landed = all(future.exception() is None for future in futures)
        del self.futures[index]
        return landed

    def pop_blocked_seconds(self, index: int) -> float:
        """Seconds the consumer of batch ``index`` waited on unfinished layers."""
        return self.blocked_seconds.pop(index, 0.0)

    def reset(self) -> None:
        self.producer_index = -1
        self.consumer_index = -1
        self.futures.clear()
        self.blocked_seconds.clear()


class TransferReady(NamedTuple):
    events: list[torch.cuda.Event]

    def synchronize(self) -> None:
        for event in self.events:
            event.synchronize()

    def wait(self, stream: torch.cuda.Stream) -> None:
        for event in self.events:
            stream.wait_event(event)


class UnifiedCacheLinker(ABC):
    """External KV store reached directly from the device pools.

    Out-of-tree linkers are constructed per worker as
    ``Linker(server_args, params, components=..., extra_config=..., forward_stream=...)``.
    Store ``forward_stream`` and use ``record_transfer_ready()`` to gate loads
    and offloads. ``layer_done_counter`` provides ``set_consumer(index)`` and
    ``wait_until(layer)``. Report completion only after device copies finish.
    """

    layer_done_counter: object
    pools: dict[PoolName, object]
    load_mode = "layer_wise"
    prefetch_policy = "timeout"
    # None when the current stream is the only one using the pages.
    forward_stream: Optional[torch.cuda.Stream] = None

    def record_transfer_ready(self) -> TransferReady:
        """Record what a transfer waits on before it touches device pages.

        The current stream computed the page indices; under read-done the
        forward in flight may still use those pages, including freed ones.
        """
        indices_ready = device_module.Event()
        indices_ready.record()
        events = [indices_ready]
        if self.forward_stream is not None:
            forward_done = device_module.Event()
            forward_done.record(self.forward_stream)
            events.append(forward_done)
        return TransferReady(events)

    def prefetch(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        """Read all layers; the future completes after all device writes stop."""
        return None

    @abstractmethod
    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        """Return every prefix length (in pages) that is fully restorable.

        A length is included only when *all* pools satisfy their hit policy at
        that exact boundary (contiguous prefix pools, plus each trailing-window
        pool's window ending there). Trailing-window state (SWA / compress
        state) only exists at offloaded node boundaries, so the set is sparse
        and generally non-contiguous -- returning just the local maximum would
        let the tree pick a length that is invalid on another rank.

        Local to this rank; the tree intersects the sets across ranks.
        """

    renew_prefix_on_lookup = False

    def renew(self, transfers: list[PoolTransfer]) -> None:
        """Renew the store leases of pages this rank already holds on device."""

    @abstractmethod
    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        """Queue a load into the given device indices.

        The transfer is executed by the next ``start_layer_wise_loading`` call,
        not here.
        """

    @abstractmethod
    def start_layer_wise_loading(self) -> int:
        """Start queued loads and return the layer-counter consumer index."""

    @abstractmethod
    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        """Wait until the batch started as ``counter_index`` stops writing to
        device memory; True when every layer landed."""

    @abstractmethod
    def cancel_queued_load(self, rid: str) -> bool:
        """Cancel a load that has not started yet."""

    @abstractmethod
    def offload(
        self, transfers: list[PoolTransfer], session_id: Optional[str] = None
    ) -> bool:
        """Queue every transfer for atomic persistence.

        ``session_id`` names the session whose insert produced the transfers,
        when known; backends may attribute the stored objects to it.
        """

    @abstractmethod
    def num_completed_offloads(self) -> int:
        """Return the number of completed offloads waiting to be consumed."""

    @abstractmethod
    def pop_completed_offload(self) -> bool:
        """Consume the oldest completed offload and return its result."""

    @abstractmethod
    def reset(self) -> None:
        """Quiesce all transfers and reset backend state before returning."""

    @abstractmethod
    def close(self) -> None:
        """Quiesce all transfers and release backend resources."""


class ExternalCacheHitMarker(NamedTuple):
    """What ``match`` found in the external store, consumed by ``load_back``.

    ``tail_hashes`` are the per-page storage hashes of the restorable tail,
    starting at ``device_hit_len``.
    """

    tail_hashes: list[str]
    device_hit_len: int


@dataclass
class _ExternalCachePrefetch:
    key: RadixKey
    anchor_node_id: NodeId
    anchor_lock: DecLockRefParams
    component_transfers: list[tuple[TreeComponent, PoolTransfer]]
    future: Future[bool] | None = None
    timeout_s: float = 0.0
    wait_started: float | None = None
    discard: bool = False
    # Outcome label when it ends unpublished for a known reason; "failed" otherwise.
    stop_reason: str = ""
    # Issued again after an earlier attempt of the same request was refused.
    is_retry: bool = False


class _RejectedPrefetch(NamedTuple):
    """A prefetch refused before its read was queued, owed another attempt."""

    num_tokens: int
    retries_left: int


class _HeldPrefetch(NamedTuple):
    """A published prefetch kept locked until its owner is admitted."""

    node_id: NodeId
    lock: DecLockRefParams
    num_tokens: int


@dataclass
class _ReserveWait:
    """A request whose prefetch waits for room it can keep until admission."""

    req: Req
    # Restored tokens the read takes, and the room it asks for: those plus the
    # first chunk the request computes once admitted.
    num_tokens: int
    room_tokens: int
    # What the request still computes once the read has landed.
    tail_tokens: int
    since: float
    # Arrival in line, the same on every rank (clocks are not).
    order: int


class _PendingOffload(NamedTuple):
    lock_node_id: NodeId
    lock_params: DecLockRefParams
    publish_node_ids: list[NodeId]
    queued_at: float


class UnifiedCacheLinkerWrapper:
    """Drives an external KV store on behalf of one :class:`UnifiedRadixCache`."""

    def __init__(
        self,
        cache: UnifiedRadixCache,
        cache_linker: UnifiedCacheLinker,
    ):
        # The linker keeps every window slot of the tree, each as its own pool.
        windows = cache.window_slots()
        supported = _EXTERNAL_LINKER_SUPPORTED_COMPONENTS | set(windows)
        unsupported = set(cache.tree_components) - supported
        if unsupported:
            names = ", ".join(
                component.name for component in sorted(unsupported, key=int)
            )
            raise ValueError(
                "External cache linker supports only Full, window and Mamba tree "
                f"components; unsupported: {names}"
            )

        self.cache = cache
        self.cache_linker = cache_linker
        self.load_mode = cache_linker.load_mode
        if self.load_mode == "prefetch" and cache.pp_size > 1:
            raise ValueError("External linker prefetch currently requires PP=1.")
        self._windows = tuple(cache.components[slot] for slot in windows)
        # A window whose pages the store lacks tombstones restored tails instead.
        self._skipped_windows = tuple(
            window
            for window in self._windows
            if window.pool_name not in cache_linker.pools
        )
        self._components = tuple(
            component
            for component in cache._components_tuple
            if not any(component is window for window in self._skipped_windows)
        )
        # rid -> what match found, consumed by the next init_load_back.
        self.hit_markers: dict[str, ExternalCacheHitMarker] = {}
        self.prefetches: dict[CacheRequestHandle, _ExternalCachePrefetch] = {}
        # Requests loading in the batch being built, then its counter index once
        # the batch starts; finish_loads consumes both after its forward.
        self.inflight_load_rids: list[str] = []
        # Loaded tails stay outside the tree until their forward completes.
        self.private_load_indices: dict[str, torch.Tensor] = {}
        self.inflight_load_index = -1
        # Offloads in flight, each holding a lock on its node until it lands.
        self.pending_offloads: list[_PendingOffload] = []
        # Page-aligned radix-key prefix excluded from offload during an insert.
        self.offload_skip_prefix_len = 0
        # A chunked continuation that admission parked for lack of memory. While
        # set, prefetch reads yield to it: none is issued until a pass after the
        # one that admits it (its chunk is then allocated), or until it leaves.
        self.protected_continuation: Optional[CacheRequestHandle] = None
        self.protected_continuation_admitted = False
        # Requests owed one prefetch attempt once no continuation is protected
        # and their reclaimed read, if any, has retired. Ordered set.
        self.deferred_prefetches: dict[CacheRequestHandle, None] = {}
        # Deferred requests whose last attempt was refused. Each waits for the
        # KV pool to have room for its read, so a full pool costs no lookups.
        self.rejected_prefetches: dict[CacheRequestHandle, _RejectedPrefetch] = {}
        self.rejected_prefetch_retries = max(
            0, envs.SGLANG_LINKER_PREFETCH_REJECTED_RETRIES.get()
        )
        # Published prefetches stay locked until their owner is admitted or
        # leaves, up to this share of the full-attention pool. Off at 0: the
        # pages are then plain cache another request's allocation may evict.
        self.prefetch_hold_ratio = min(
            1.0, max(0.0, envs.SGLANG_LINKER_PREFETCH_HOLD_RATIO.get())
        )
        self.held_prefetches: dict[CacheRequestHandle, _HeldPrefetch] = {}
        self.held_prefetch_tokens = 0
        # Where each published prefetch ended, until its request is admitted.
        self.published_prefetch_ends: dict[CacheRequestHandle, int] = {}
        # Reserve mode, off at 0. A prefetch is issued only while what all
        # prefetches hold (slots being read plus published, locked prefixes)
        # stays within this share of the full-attention pool and the pool has
        # room for the read and its request's first chunk. Every published
        # prefetch is then held, whatever the hold ratio, and a request that
        # finds no room waits in ``reserve_waiting`` instead of reading KV
        # that would be evicted before its admission. Waits and holds are
        # both bounded, see expire_reservations.
        self.prefetch_reserve_ratio = min(
            1.0, max(0.0, envs.SGLANG_LINKER_PREFETCH_RESERVE_RATIO.get())
        )
        self.prefetch_reserve_wait_s = max(
            0.0, envs.SGLANG_LINKER_PREFETCH_RESERVE_WAIT_S.get()
        )
        # A held prefix is protected this long. A request the policy keeps
        # passing over would otherwise pin its share of the budget for good.
        self.prefetch_reserve_hold_s = max(
            0.0, envs.SGLANG_LINKER_PREFETCH_RESERVE_HOLD_S.get()
        )
        # A queued request admission refused for memory pauses new reads for
        # this long before any published prefix is given back to it.
        self.prefetch_reserve_yield_grace_s = max(
            0.0, envs.SGLANG_LINKER_PREFETCH_RESERVE_YIELD_GRACE_S.get()
        )
        self.refused_request: Optional[CacheRequestHandle] = None
        self.refused_since = 0.0
        self.refusal_grace_over = False
        # Requests waiting for room. Room goes first to the one with the least
        # left to compute after its read, the one admission takes next.
        self.reserve_waiting: dict[CacheRequestHandle, _ReserveWait] = {}
        self.reserve_wait_count = 0
        # Requests whose wait ran out: no further read is tried for them.
        self.reserve_expired: set[CacheRequestHandle] = set()
        # The one read issued past the budget for a request whose wait ran out.
        self.overbudget_request: Optional[CacheRequestHandle] = None
        # When each hold began, on this rank's clock.
        self.hold_since: dict[CacheRequestHandle, float] = {}
        # Waits and holds are checked for expiry once per this many passes.
        self.reserve_expiry_period = 4
        self.reserve_expiry_tick = 0
        self.reserve_last_report = 0.0
        # The pool is empty here, so this is its whole size.
        self.full_pool_tokens = self._kv_room() if self.prefetch_reserve_ratio else 0
        # One prefill chunk, set by the scheduler; caps the first-chunk room.
        self.running_chunk_tokens: Optional[int] = None
        if self.prefetch_reserve_ratio > 0:
            logger.info(
                "External linker prefetch reserve mode: pool=%d tokens, "
                "budget=%d tokens (ratio %.2f), wait=%.1fs, hold=%.1fs, "
                "yield grace=%.1fs",
                self.full_pool_tokens,
                self._reserve_budget(),
                self.prefetch_reserve_ratio,
                self.prefetch_reserve_wait_s,
                self.prefetch_reserve_hold_s,
                self.prefetch_reserve_yield_grace_s,
            )

        cache.tree_core.enable_external_cache_linker = True
        cache.write_through_threshold = 1
        self.metrics = cache.metrics_collector
        if self.metrics is not None:
            self.metrics.init_linker_metrics()

    @property
    def layer_done_counter(self) -> object:
        return self.cache_linker.layer_done_counter

    def has_hit(self, rid: str) -> bool:
        return rid in self.hit_markers

    # ---- match: probe the remote store and report host_hit_length ----

    def match(self, key: RadixKey, req: Req, result: MatchResult) -> MatchResult:
        cache = self.cache
        key, _ = key.maybe_to_bigram_view(cache.tree_core.is_eagle)
        page = cache.page_size
        device_hit_len = result.device_prefix_len
        if self.load_mode == "prefetch":
            # Prefetch is issued on enqueue; only completed GPU KV is matchable.
            return result
        if device_hit_len >= len(key):
            return result

        tail_hashes = self._tail_hashes(key, result, device_hit_len)
        if not tail_hashes:
            return result

        lookup_transfers = []
        for component in self._components:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOOKUP, None, tail_hashes
            )
            if transfer is None:
                return result
            lookup_transfers.append(transfer)
        by_pool = {transfer.name: transfer for transfer in lookup_transfers}

        # Tail-relative: page 0 of `tail_hashes` is the first uncached page.
        hit_pages = self._sync_restorable_prefix(
            self.cache_linker.lookup(req.rid, lookup_transfers),
            num_pages=len(tail_hashes),
            device_hit_pages=0,
        )
        self._record_lookup(len(tail_hashes) * page, hit_pages * page)
        if hit_pages == 0:
            return result
        hit_tokens = hit_pages * page

        # Mamba keeps a single state slot per node, so a hit is worth one slot.
        mamba_host_hit_length = 1 if PoolName.MAMBA in by_pool else 0

        self.hit_markers[req.rid] = ExternalCacheHitMarker(
            tail_hashes=list(tail_hashes[:hit_pages]),
            device_hit_len=device_hit_len,
        )
        window_hits = dict(result.window_host_hit_lengths)
        for window in self._windows:
            transfer = by_pool.get(window.pool_name)
            hit = min(len(transfer.keys), hit_pages) * page if transfer else 0
            name = window.window_sub_pool
            window_hits[name] = max(window_hits.get(name, 0), hit)
        return result._replace(
            last_host_node=result.best_match_node,
            host_hit_length=hit_tokens,
            window_host_hit_lengths=window_hits,
            mamba_host_hit_length=max(
                result.mamba_host_hit_length, mamba_host_hit_length
            ),
        )

    def prefetch(self, req: Req, *, over_budget: bool = False) -> None:
        """Stage a queued request; publish only after all ranks succeed.

        ``over_budget`` is the last attempt of a request whose wait for reserved
        room ran out: the read is issued if the pool has room, whatever the
        reserve budget says, and is never deferred again.
        """
        if self.load_mode != "prefetch":
            return
        request = req.cache_request_handle
        for previous in list(self.reserve_waiting):
            if previous.rid == request.rid and previous != request:
                del self.reserve_waiting[previous]
        self.reserve_expired = {
            previous
            for previous in self.reserve_expired
            if previous.rid != request.rid or previous == request
        }
        if request in self.reserve_expired and not over_budget:
            return
        for previous in self.prefetches:
            if previous.rid == request.rid and previous != request:
                self._cancel_prefetch(previous, reason="released")
        for previous in list(self.deferred_prefetches):
            if previous.rid == request.rid and previous != request:
                del self.deferred_prefetches[previous]
                self.rejected_prefetches.pop(previous, None)
        for previous in list(self.held_prefetches):
            if previous.rid == request.rid and previous != request:
                self._release_hold(previous, "replaced")
        if self.cache.disable or request in self.prefetches:
            return
        if self.protected_continuation is not None:
            # Returns before any collective: the gate is rank-identical state.
            self.deferred_prefetches[request] = None
            return
        rejected = self.rejected_prefetches.pop(request, None)
        waiting = self.reserve_waiting.pop(request, None)
        retries_left = (
            self.rejected_prefetch_retries
            if rejected is None
            else rejected.retries_left
        )
        req.init_next_round_input(self.cache, cow_mamba=False)
        if is_virtual_node(req.last_node) or req.positional_embed_overrides is not None:
            return
        page = self.cache.page_size
        key = RadixKey(
            req.full_untruncated_fill_ids,
            extra_key=req.extra_key,
            cache_salt=req.cache_salt,
            is_bigram=self.cache.tree_core.is_eagle,
            limit=req._compute_max_prefix_len(len(req.full_untruncated_fill_ids)),
        ).page_aligned(page)
        start = req.prefix_len
        last_hash = self.cache.get_last_hash_value(req.last_node)
        if len(key) <= start or (start and last_hash is None):
            return
        hashes = get_storage_hash_str(key[start:], last_hash, page_size=page)
        lookups = [
            c.build_external_linker_transfer(LinkerTransferPhase.LOOKUP, None, hashes)
            for c in self._components
        ]
        if any(t is None for t in lookups):
            return
        try:
            # TODO: Run storage lookup asynchronously to avoid blocking scheduling.
            restorable = self.cache_linker.lookup(req.rid, lookups)
        except Exception:
            logger.warning("External linker prefetch lookup failed", exc_info=True)
            if self.metrics is not None:
                self.metrics.increment_linker_failures("lookup")
            restorable = []
        lengths = self._sync_restorable_lengths(
            restorable, num_pages=len(hashes), device_hit_pages=0
        )
        pages = lengths[-1] if lengths else 0
        self._record_lookup(len(hashes) * page, pages * page)
        self._renew_device_prefix(req, start // page)
        if pages and self.prefetch_reserve_ratio > 0:
            pages = self._reserve_room(
                req,
                start,
                lengths,
                waiting=waiting,
                first_attempt=waiting is None and rejected is None,
                over_budget=over_budget,
            )
        self._set_reserve_gauges()
        if not pages:
            return
        end = start + pages * page
        state = _ExternalCachePrefetch(
            key[:end],
            req.last_node,
            self.cache.inc_lock_ref(req.last_node).to_dec_params(),
            [],
            timeout_s=self.cache.prefetch_timeout_base
            + len(hashes) * self.cache.prefetch_timeout_per_page,
            is_retry=rejected is not None,
        )
        self.prefetches[request] = state
        if self.prefetch_reserve_ratio > 0:
            self._count_reservation("issued")
        try:
            for component in self._components:
                transfer = component.build_external_linker_transfer(
                    LinkerTransferPhase.LOAD, None, hashes[:pages]
                )
                if transfer is None:
                    break
                state.component_transfers.append((component, transfer))
            if len(state.component_transfers) == len(self._components):
                state.future = self.cache_linker.prefetch(
                    [t for _, t in state.component_transfers]
                )
        except Exception:
            logger.warning("External linker prefetch submission failed", exc_info=True)
        accepted = torch.tensor([state.future is not None], dtype=torch.int)
        self.cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
        if not accepted.item():
            state.stop_reason = "rejected"
            self._cancel_prefetch(request)
            self.check_prefetch_events()
            if retries_left > 0:
                self.rejected_prefetches[request] = _RejectedPrefetch(
                    pages * page, retries_left - 1
                )
                self.deferred_prefetches[request] = None
            elif rejected is not None:
                self._count_retry("exhausted")
        self._set_reserve_gauges()

    # ---- reserve mode: read only what the pool can keep until admission ----

    def reserved_tokens(self) -> int:
        """Full-attention tokens prefetch owns: being read, or published and held."""
        return self.prefetch_size(PoolName.KV) + self.held_prefetch_tokens

    def _reserve_budget(self) -> int:
        return int(self.prefetch_reserve_ratio * self.full_pool_tokens)

    def _reserve_fits(self, num_tokens: int, room_tokens: int) -> bool:
        """Rank-identical: the pool, the tree and the prefetch set are the same
        on every rank of the attention group."""
        return (
            not self._reserve_paused()
            and self.reserved_tokens() + num_tokens <= self._reserve_budget()
            and self._kv_room() >= room_tokens
        )

    def _reserve_paused(self) -> bool:
        """A queued request was refused for memory and its grace is running:
        no read is issued, so the pool drains to it as holds are used."""
        return self.refused_request is not None and not self.refusal_grace_over

    def _clear_refusal(self) -> None:
        self.refused_request = None
        self.refusal_grace_over = False

    def _spare_holds(self, request: CacheRequestHandle) -> bool:
        """Whether a refusal of ``request`` leaves the holds alone for now.
        Rank-identical: the grace verdict comes from expire_reservations."""
        if self.prefetch_reserve_ratio <= 0 or self.prefetch_reserve_yield_grace_s <= 0:
            return False
        if self.refused_request is None:
            self.refused_request = request
            self.refused_since = time.perf_counter()
            self.refusal_grace_over = False
            self._count_reservation("yield_paused")
        return not self.refusal_grace_over

    def _first_chunk_tokens(self, req: Req, end: int) -> int:
        tail = max(0, len(req.full_untruncated_fill_ids) - end)
        chunk = self.running_chunk_tokens
        return min(tail, chunk) if chunk is not None and chunk > 0 else tail

    def _reserve_room(
        self,
        req: Req,
        start: int,
        lengths: list[int],
        *,
        waiting: Optional[_ReserveWait],
        first_attempt: bool,
        over_budget: bool,
    ) -> int:
        """Pages of ``req``'s restorable prefix to read now; 0 to read nothing.

        The read is issued only if its tokens fit the reserve budget and the
        pool has room for them and for the request's first chunk. Otherwise the
        request waits for room. A prefix the budget can never hold is cut to
        the longest restorable length that fits (a partial restore) or, when
        there is none, left to be computed. A request that already holds a
        restored prefix never waits for more: it runs on what it has.
        """
        page = self.cache.page_size
        request = req.cache_request_handle
        held = self.held_prefetches.get(request)
        limit = min(
            self._reserve_budget() - (held.num_tokens if held is not None else 0),
            self.full_pool_tokens - self._first_chunk_tokens(req, start),
        )
        pages = lengths[-1]
        if pages * page > limit and not over_budget:
            pages = max((n for n in lengths if n * page <= limit), default=0)
            if first_attempt:
                self._count_reservation(
                    "fallback_partial" if pages else "fallback_compute"
                )
            if not pages:
                return 0
        num_tokens = pages * page
        tail_tokens = max(0, len(req.full_untruncated_fill_ids) - start - num_tokens)
        room_tokens = num_tokens + self._first_chunk_tokens(req, start + num_tokens)
        if over_budget:
            if self._reserve_paused():
                return 0
            return pages if self._kv_room() >= room_tokens else 0
        if self._reserve_fits(num_tokens, room_tokens):
            return pages
        if held is not None:
            return 0
        if waiting is None:
            self.reserve_wait_count += 1
            waiting = _ReserveWait(
                req, 0, 0, 0, time.perf_counter(), self.reserve_wait_count
            )
            self._count_reservation("deferred")
        self.reserve_waiting[request] = replace(
            waiting,
            req=req,
            num_tokens=num_tokens,
            room_tokens=room_tokens,
            tail_tokens=tail_tokens,
        )
        return 0

    def _issue_reserve_waiting(self, waiting_queue: Sequence[Req]) -> None:
        """Issue the read of every waiting request that fits, the one with the
        least left to compute first (then the one that came first). One that
        does not fit is passed over, so a large prefix at the front never keeps
        room from the requests behind it; its own wait is bounded by expiry. A
        request not in the queue yet (still bootstrapping) is passed over too."""
        if self._reserve_paused():
            return
        queued = {req.cache_request_handle for req in waiting_queue}
        in_line = sorted(
            (
                item
                for item in self.reserve_waiting.items()
                if item[0] in queued and item[0] not in self.prefetches
            ),
            key=lambda item: (item[1].tail_tokens, item[1].order),
        )
        spare = self._reserve_budget() - self.reserved_tokens()
        room = self._kv_room()
        for request, waiting in in_line:
            # Rank-identical: the pool, the tree and the prefetch set are the
            # same on every rank, so all ranks enter the same lookups.
            if waiting.num_tokens > spare or waiting.room_tokens > room:
                continue
            self.prefetch(waiting.req)
            spare = self._reserve_budget() - self.reserved_tokens()
            room = self._kv_room()

    def expire_reservations(self, waiting_queue: Sequence[Req] = ()) -> None:
        """End the holds and the waits that lasted longer than their bounds.

        Runs from the scheduling pass itself: admission may never reach a
        request the policy ranks last, so neither its wait nor its hold can
        end there. A hold that ends becomes plain cache and gives its share of
        the budget back. A request whose wait ends is served like any other if
        it fits now; if not it gets one read past the budget when the pool has
        room and no other such read is out; otherwise it is admitted without a
        prefetch. Decided by any rank's clock.
        """
        if self.prefetch_reserve_ratio <= 0:
            return
        self.reserve_expiry_tick += 1
        if self.reserve_expiry_tick % self.reserve_expiry_period:
            return
        waits = sorted(self.reserve_waiting.items(), key=lambda item: item[1].order)
        holds = list(self.held_prefetches)
        paused = self._reserve_paused()
        if not waits and not holds and not paused:
            return
        now = time.perf_counter()
        self._report_reserve_state(now, waits, waiting_queue)
        expired = torch.tensor(
            [now - waiting.since > self.prefetch_reserve_wait_s for _, waiting in waits]
            + [
                now - self.hold_since.get(request, now) > self.prefetch_reserve_hold_s
                for request in holds
            ]
            + [
                paused
                and now - self.refused_since > self.prefetch_reserve_yield_grace_s
            ],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(expired, torch.distributed.ReduceOp.MAX)
        flags = expired.tolist()
        if flags.pop():
            # The refused request is still queued: holds are given back to it
            # from its next refusal on, and reads may be issued again.
            self.refusal_grace_over = True
            self._count_reservation("yield_grace_expired")
        for request, flag in zip(holds, flags[len(waits) :]):
            if flag:
                self._release_hold(request, "expired")
        for (request, waiting), flag in zip(waits, flags):
            if not flag:
                continue
            can_read = (
                request not in self.prefetches and self.protected_continuation is None
            )
            if can_read and self._reserve_fits(waiting.num_tokens, waiting.room_tokens):
                # Room appeared in this very pass, from the holds that ended.
                self.prefetch(waiting.req)
                if request not in self.reserve_waiting:
                    continue
            del self.reserve_waiting[request]
            self.reserve_expired.add(request)
            outcome = "fallback_expired"
            if (
                can_read
                and not self._overbudget_out()
                and self._kv_room() >= waiting.room_tokens
            ):
                self.prefetch(waiting.req, over_budget=True)
                if request in self.prefetches:
                    self.overbudget_request = request
                    outcome = "fallback_overbudget"
            self._count_reservation(outcome)
        self._set_reserve_gauges()

    def _overbudget_out(self) -> bool:
        request = self.overbudget_request
        if request is None:
            return False
        if request in self.prefetches or request in self.held_prefetches:
            return True
        self.overbudget_request = None
        return False

    def _report_reserve_state(
        self, now: float, waits, waiting_queue: Sequence[Req]
    ) -> None:
        """One log line per 10 s while requests wait: what holds the room."""
        if not waits or now - self.reserve_last_report < 10.0:
            return
        self.reserve_last_report = now
        needs = [waiting.num_tokens for _, waiting in waits]
        queued = {req.cache_request_handle for req in waiting_queue}
        largest = max(
            self.held_prefetches.items(),
            key=lambda item: item[1].num_tokens,
            default=None,
        )
        logger.info(
            "Linker prefetch reserve: waiting=%d (in queue %d, oldest %.1fs, "
            "need min=%d max=%d) reading=%d tokens in %d reads, held=%d tokens in "
            "%d holds (%d owners in queue, oldest %.1fs, largest %d tokens for "
            "%.1fs) budget=%d room=%d paused=%d",
            len(waits),
            sum(request in queued for request, _ in waits),
            now - min(waiting.since for _, waiting in waits),
            min(needs),
            max(needs),
            self.prefetch_size(PoolName.KV),
            len(self.prefetches),
            self.held_prefetch_tokens,
            len(self.held_prefetches),
            sum(request in queued for request in self.held_prefetches),
            now - min(self.hold_since.values(), default=now),
            largest[1].num_tokens if largest is not None else 0,
            now - self.hold_since.get(largest[0], now) if largest is not None else 0,
            self._reserve_budget(),
            self._kv_room(),
            self._reserve_paused(),
        )

    def _count_reservation(self, outcome: str) -> None:
        if self.metrics is not None:
            self.metrics.increment_linker_prefetch_reservations(outcome)

    def _set_reserve_gauges(self) -> None:
        if self.metrics is not None and self.prefetch_reserve_ratio > 0:
            self.metrics.set_linker_prefetch_reserved(
                self.reserved_tokens(), len(self.reserve_waiting)
            )

    def check_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        state = self.prefetches.get(request)
        if state is None and request in self.reserve_waiting:
            # Waiting for room: admitting it now would compute the whole prefix.
            # expire_reservations bounds the wait.
            return False
        if state is None or state.discard:
            return True
        policy = self.cache.prefetch_stop_policy
        if policy == "wait_complete":
            return False
        if policy == "timeout":
            now = time.perf_counter()
            expired = torch.tensor(
                state.wait_started is not None
                and now - state.wait_started > state.timeout_s,
                dtype=torch.int,
            )
            self.cache._all_reduce_attn_groups(expired, torch.distributed.ReduceOp.MAX)
            if not expired.item():
                if state.wait_started is None:
                    state.wait_started = now
                return False
        # Consume any fully completed read before stopping. Running reads keep
        # their private slots until every rank has stopped writing to them.
        self.check_prefetch_events()
        state = self.prefetches.get(request)
        if state is not None and not state.stop_reason:
            state.stop_reason = "stopped"
        self._cancel_prefetch(request)
        return True

    def _cancel_prefetch(self, request: CacheRequestHandle, reason: str = "") -> None:
        state = self.prefetches.get(request)
        if state is not None:
            if reason and not state.stop_reason:
                state.stop_reason = reason
            state.discard = True
            if state.future is not None:
                state.future.cancel()

    def report_continuation(
        self,
        *,
        request: CacheRequestHandle,
        admitted: bool,
        parked_for_memory: bool,
        need_tokens: Optional[int] = None,
    ) -> None:
        """Admission's verdict on the chunked continuation this pass. One parked
        for lack of memory outranks every speculative read.

        In reserve mode with ``need_tokens`` (its next chunk) the latest holds
        go first and only until the pool has that much room; reads in flight
        are cancelled only if the holds were not enough."""
        if self.load_mode != "prefetch":
            return
        if admitted:
            if request == self.protected_continuation:
                self.protected_continuation_admitted = True
            return
        if not parked_for_memory:
            return
        self.protected_continuation = request
        self.protected_continuation_admitted = False
        if self.prefetch_reserve_ratio > 0 and need_tokens is not None:
            if self.yield_holds(keep=request, need_tokens=need_tokens):
                self._count_reservation("yield_continuation")
            if self._kv_room() >= need_tokens:
                return
        # Cancelled reads free their slots through check_prefetch_events once
        # every rank has stopped writing; each owner gets one retry afterwards.
        for victim, state in self.prefetches.items():
            if not state.discard:
                self._cancel_prefetch(victim)
                self.deferred_prefetches[victim] = None
        if self.yield_holds() and self.prefetch_reserve_ratio > 0:
            self._count_reservation("yield_continuation")

    def release_protection(
        self, *, chunked_request: Optional[CacheRequestHandle]
    ) -> None:
        """Run at the start of each scheduling pass, before admission can return."""
        if self.protected_continuation is None:
            return
        if (
            self.protected_continuation_admitted
            or chunked_request != self.protected_continuation
        ):
            self._clear_protection()

    def _clear_protection(self) -> None:
        self.protected_continuation = None
        self.protected_continuation_admitted = False

    def issue_deferred_prefetches(self, waiting_queue: Sequence[Req]) -> None:
        """Give each deferred request still waiting its prefetch attempt, in
        queue order, once no continuation is protected. One whose last attempt
        was refused waits until the KV pool can hold its read."""
        self.expire_reservations(waiting_queue)
        if self.protected_continuation is not None:
            return
        if self.reserve_waiting:
            self._issue_reserve_waiting(waiting_queue)
        if not self.deferred_prefetches:
            return
        room = self._kv_room() if self.rejected_prefetches else 0
        for req in waiting_queue:
            request = req.cache_request_handle
            if request in self.deferred_prefetches and request not in self.prefetches:
                rejected = self.rejected_prefetches.get(request)
                if rejected is not None:
                    # Rank-identical: the pool and the tree are the same on
                    # every rank, so all ranks skip or all enter the collectives.
                    if room < rejected.num_tokens:
                        continue
                    room -= rejected.num_tokens
                del self.deferred_prefetches[request]
                self.prefetch(req)

    def _kv_room(self) -> int:
        """Full-attention KV slots a new read can take: free or evictable."""
        storage, sub_pool = self.cache.components[
            ComponentType.FULL
        ].storage_and_sub_pool()
        return storage.available_units(sub_pool) + self.cache.full_evictable_size()

    def revoke_deferred_prefetch(self, request: CacheRequestHandle) -> None:
        """The request was admitted: it holds its own prefix from here on."""
        self.deferred_prefetches.pop(request, None)
        self.reserve_waiting.pop(request, None)
        self.reserve_expired.discard(request)
        if request == self.refused_request:
            self._clear_refusal()
        if self.rejected_prefetches.pop(request, None) is not None:
            self._count_retry("revoked")
        self._release_hold(request, "admitted")

    def _count_retry(self, outcome: str) -> None:
        if self.metrics is not None:
            self.metrics.increment_linker_prefetch_retries(outcome)

    def _hold_prefetch(
        self, request: CacheRequestHandle, node_id: NodeId, num_tokens: int
    ) -> None:
        if request in self.held_prefetches:
            return
        if self.prefetch_reserve_ratio <= 0:
            # Reserve mode bounded the read when it was issued instead.
            if self.prefetch_hold_ratio <= 0:
                return
            storage, sub_pool = self.cache.components[
                ComponentType.FULL
            ].storage_and_sub_pool()
            capacity = (
                storage.available_units(sub_pool)
                + self.cache.full_evictable_size()
                + self.cache.full_protected_size()
            )
            if (
                self.held_prefetch_tokens + num_tokens
                > self.prefetch_hold_ratio * capacity
            ):
                self._count_hold("capped")
                return
        lock = self.cache.inc_lock_ref(node_id).to_dec_params()
        self.held_prefetches[request] = _HeldPrefetch(node_id, lock, num_tokens)
        self.held_prefetch_tokens += num_tokens
        if self.prefetch_reserve_ratio > 0:
            self.hold_since[request] = time.perf_counter()

    def _release_hold(self, request: CacheRequestHandle, outcome: str) -> None:
        held = self.held_prefetches.pop(request, None)
        if held is not None:
            self.hold_since.pop(request, None)
            self.held_prefetch_tokens -= held.num_tokens
            self.cache.dec_lock_ref(held.node_id, held.lock)
            self._count_hold(outcome)
            if self.prefetch_reserve_ratio > 0:
                self._count_reservation(
                    {
                        "admitted": "used",
                        "yielded": "yielded",
                        "expired": "hold_expired",
                    }.get(outcome, "released")
                )
                self._set_reserve_gauges()

    def _count_hold(self, outcome: str) -> None:
        if self.metrics is not None:
            self.metrics.increment_linker_prefetch_holds(outcome)

    def yield_holds(
        self,
        keep: Optional[CacheRequestHandle] = None,
        need_tokens: Optional[int] = None,
    ) -> int:
        """Admission lacked KV for a request: give back held prefetches so a
        hold never starves the queue. Returns how many were given back.

        With ``need_tokens`` the latest holds go first and the rest stay once
        the pool has that much room; at least one always goes, so each refused
        pass makes progress. Without it every other hold goes.
        """
        released = 0
        for request in reversed(list(self.held_prefetches)):
            if request == keep:
                continue
            if need_tokens is not None and released and self._kv_room() >= need_tokens:
                break
            self._release_hold(request, "yielded")
            released += 1
        return released

    def yield_holds_for(self, req: Req, chunk_size: Optional[int] = None) -> None:
        """Admission lacked KV for ``req``: give back other requests' holds
        until the pool has room for what it computes next, one chunk at most.

        With a yield grace the holds stay for now: new reads pause instead, and
        the pool drains to ``req`` as the held prefixes are used. They are given
        back only if it is still refused when the grace has run out."""
        if self._spare_holds(req.cache_request_handle):
            return
        need = len(req.full_untruncated_fill_ids) - req.prefix_len
        if chunk_size is not None and chunk_size > 0:
            need = min(need, chunk_size)
        if self.yield_holds(keep=req.cache_request_handle, need_tokens=max(need, 0)):
            if self.prefetch_reserve_ratio > 0:
                self._count_reservation("yield_admission")

    def record_admitted_prefix(
        self, request: CacheRequestHandle, prefix_len: int
    ) -> None:
        """Count published prefetch tokens the request no longer matched at its
        first admission. Later chunks of the same request are not counted."""
        end = self.published_prefetch_ends.pop(request, None)
        if end is not None and self.metrics is not None and end > prefix_len:
            self.metrics.increment_linker_prefetch_lost_tokens(end - prefix_len)

    def prefetch_size(self, pool: PoolName) -> int:
        """Device slots still owned by prefetch, including discarded writes."""
        return sum(
            len(transfer.device_indices)
            for state in self.prefetches.values()
            for _, transfer in state.component_transfers
            if transfer.name == pool and transfer.device_indices is not None
        )

    def check_prefetch_events(self) -> None:
        if not self.prefetches:
            return
        pending = list(self.prefetches.items())
        progress = []
        for _, state in pending:
            future = state.future
            done = future is None or future.done()
            landed = False
            try:
                if done and future is not None and not future.cancelled():
                    landed = future.result() is True
            except Exception:
                logger.warning("External linker prefetch failed", exc_info=True)
            progress.append([done, landed and not state.discard])
        # Keep the same operation order on every rank, including discarded
        # reads. Local cancellation must not change collective participation.
        verdicts = torch.tensor(progress, dtype=torch.int)
        self.cache._all_reduce_attn_groups(verdicts, torch.distributed.ReduceOp.MIN)
        for (request, _), (done, landed) in zip(pending, verdicts.tolist()):
            if done:
                self._finish_prefetch(request, publish=bool(landed))

    def _finish_prefetch(self, request: CacheRequestHandle, *, publish: bool) -> None:
        state = self.prefetches.pop(request, None)
        if state is None:
            return
        # Event polling or reset/close has already quiesced every device writer.
        if state.future is not None:
            assert state.future.done()
        end = len(state.key)
        if self.metrics is not None:
            outcome = "published" if publish else (state.stop_reason or "failed")
            self.metrics.increment_linker_prefetch_requests(outcome)
        try:
            if not publish:
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT, None, state.component_transfers, end
                )
                if self.prefetch_reserve_ratio > 0:
                    self._count_reservation("released")
                return
            by_pool = {t.name: t for _, t in state.component_transfers}
            storage = self.cache.kv_storage()
            full = by_pool[PoolName.KV].device_indices
            start = end - len(full)
            evicted = {}
            page = self.cache.page_size
            for window in self._windows:
                transfer = by_pool.get(window.pool_name)
                if transfer is not None:
                    storage.bind_window(
                        window.window_sub_pool,
                        full[-len(transfer.device_indices) :],
                        transfer.device_indices,
                    )
                skipped = any(window is w for w in self._skipped_windows)
                kept = (window.sliding_window_size + page - 1) // page * page
                evicted[window.component_type] = end if skipped else max(0, end - kept)
            prefix = self.cache.path_device_indices(state.anchor_node_id)
            assert len(prefix) == start
            # The normal insert protects the borrowed prefix and frees duplicate
            # fetched slots. Avoid writing the just-fetched data back to storage.
            mamba = by_pool.get(PoolName.MAMBA)
            if mamba is not None:
                sub_pool = storage.tree_sub_pool(ComponentType.MAMBA.name)
                # A restored checkpoint has no pending ReplaySSM updates.
                storage.restart_replay(sub_pool, mamba.device_indices)
            inserted = self.cache.insert(
                InsertParams(
                    key=state.key,
                    value=torch.cat([prefix, full]),
                    mamba_value=mamba.device_indices if mamba is not None else None,
                    prev_prefix_len=start,
                    inserted_len=end,
                    component_evicted_seqlens=evicted,
                )
            )
            if mamba is not None and inserted.mamba_exist:
                storage.free_state_slots(sub_pool, mamba.device_indices)
            self.cache.prefetch_loaded_tokens_by_reqid[request] = len(full)
            self.cache.prefetch_loaded_storage_start_by_reqid[request] = start
            if state.is_retry:
                self._count_retry("published")
            self.published_prefetch_ends[request] = end
            if inserted.last_device_node is not None:
                self._hold_prefetch(request, inserted.last_device_node, len(full))
            elif self.prefetch_reserve_ratio > 0:
                self._count_reservation("released")
            if self.metrics is not None:
                self.metrics.increment_linker_load_tokens(len(full), "prefetch")
        finally:
            self.cache.dec_lock_ref(state.anchor_node_id, state.anchor_lock)
            self._set_reserve_gauges()

    def _renew_device_prefix(self, req: Req, device_pages: int) -> None:
        """Renew the store leases of the prefix the device holds for ``req``.

        Lookups probe only what the device lacks, so without this the head of a
        chain keeps the oldest lease in the store and is evicted before its
        tail, which then cannot be restored.
        """
        if not device_pages or not self.cache_linker.renew_prefix_on_lookup:
            return
        cache = self.cache
        hashes = (
            cache.get_prefix_hash_values(req.last_node)
            + cache.tree_core.get_hash_values(req.last_node)
        )[:device_pages]
        if len(hashes) < device_pages:
            return
        transfers = [
            c.build_external_linker_transfer(LinkerTransferPhase.LOOKUP, None, hashes)
            for c in self._components
        ]
        if any(t is None for t in transfers):
            return
        try:
            self.cache_linker.renew(transfers)
        except Exception:
            logger.warning("External linker prefix renewal failed", exc_info=True)
            if self.metrics is not None:
                self.metrics.increment_linker_failures("renew")

    def _record_lookup(self, lookup_tokens: int, hit_tokens: int) -> None:
        if self.metrics is not None:
            self.metrics.increment_linker_lookup_tokens(lookup_tokens, hit_tokens)

    def _sync_restorable_prefix(
        self, restorable: list[int], *, num_pages: int, device_hit_pages: int
    ) -> int:
        """Intersect the per-rank sets of restorable prefix lengths and return the
        longest one, or 0 when the ranks share none beyond the device prefix.

        A rank's set is sparse, so reducing per-rank maxima could land on a
        length that only some ranks can restore. On a 0/1 mask MIN is AND, which
        makes the reduction an intersection.
        """
        lengths = self._sync_restorable_lengths(
            restorable, num_pages=num_pages, device_hit_pages=device_hit_pages
        )
        return lengths[-1] if lengths else 0

    def _sync_restorable_lengths(
        self, restorable: list[int], *, num_pages: int, device_hit_pages: int
    ) -> list[int]:
        """Every prefix length all ranks can restore, in ascending order."""
        mask = torch.zeros(num_pages + 1, dtype=torch.int)
        for pages in restorable:
            if device_hit_pages < pages <= num_pages:
                mask[pages] = 1
        self.cache._all_reduce_attn_groups(mask, torch.distributed.ReduceOp.MIN)
        return mask.nonzero().flatten().tolist()

    def _tail_hashes(
        self, key: RadixKey, result: MatchResult, device_hit_len: int
    ) -> list[str]:
        """Per-page storage hashes for the device-uncached tail of the prefix."""
        last_hash = None
        if device_hit_len > 0:
            last_hash = self.cache.get_last_hash_value(result.last_device_node)
            if last_hash is None:
                # Without the anchor the tail would hash as if it started at the
                # sequence head, yielding keys that can never match.
                return []
        page = self.cache.page_size
        tail_len = (len(key) - device_hit_len) // page * page
        if tail_len == 0:
            return []
        return get_storage_hash_str(
            key[device_hit_len : device_hit_len + tail_len],
            last_hash,
            page_size=page,
        )

    # ---- init_load_back: remote -> request-private device slots ----

    def load_back(self, req: Req) -> tuple[int, NodeId]:
        """Queue the external hit into device slots owned by ``req``.

        The loaded tail extends the request's prefix but stays out of the
        tree (``req.last_node`` is unchanged): the request inserts it like
        computed KV after its forward, once :meth:`finish_loads` has confirmed
        the load.
        """
        cache = self.cache
        hit = self.hit_markers.pop(req.rid, None)
        if hit is None:
            return 0, req.last_node

        device_hit_len = hit.device_hit_len
        tail_hashes = hit.tail_hashes
        prefix_len = device_hit_len + len(tail_hashes) * cache.page_size

        # Build per-component linker transfers.
        component_transfers: list[tuple[TreeComponent, PoolTransfer]] = []
        for component in self._components:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOAD, None, tail_hashes
            )
            if transfer is None:
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT,
                    req,
                    component_transfers,
                    prefix_len,
                )
                return 0, req.last_node
            component_transfers.append((component, transfer))

        full_transfer = component_transfers[0][1]
        assert full_transfer.name == PoolName.KV
        # Queue before PREPARE touches the request, so a refused load only has
        # the allocations to undo before falling back to recompute. The result
        # depends on the transfers alone, so every rank takes the same branch.
        try:
            queued = self.cache_linker.load(
                req.rid, [transfer for _, transfer in component_transfers]
            )
        except BaseException:
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
            )
            raise
        if not queued:
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
            )
            return 0, req.last_node
        self._update_load(
            ExternalLinkerLoadPhase.PREPARE,
            req,
            component_transfers,
            prefix_len,
        )

        # Components omitted from the linker do not run their PREPARE hook.
        # Keep a non-restorable window range as tombstones instead of rebuilding
        # it from an uninitialized FULL-to-window mapping when the tail is inserted.
        for window in self._skipped_windows:
            name = window.window_sub_pool
            req.kv.set_evicted_seqlen(
                name, max(req.kv.get_evicted_seqlen(name), prefix_len)
            )

        # match placed the SWA branch point before this tail was known; a point
        # the tail covers is gone, since the request inserts the whole tail.
        if (
            req.swa_branching_seqlen is not None
            and req.swa_branching_seqlen <= prefix_len
        ):
            req.swa_branching_seqlen = None
        self.private_load_indices[req.rid] = full_transfer.device_indices
        self.inflight_load_rids.append(req.rid)
        # The tail comes from the external store, not a host tier.
        req.host_hit_is_storage = True
        return len(full_transfer.device_indices), req.last_node

    def _update_load(
        self,
        phase: ExternalLinkerLoadPhase,
        req: Req | None,
        component_transfers: list[tuple[TreeComponent, PoolTransfer]],
        prefix_len: int,
    ) -> list[PoolTransfer]:
        if not component_transfers:
            return []
        full = component_transfers[0][1]
        result = []
        transfers = (
            reversed(component_transfers)
            if phase == ExternalLinkerLoadPhase.ABORT
            else component_transfers
        )
        for component, transfer in transfers:
            transfer = component.update_external_linker_load(
                phase, req, full, transfer, prefix_len
            )
            if transfer is not None:
                result.append(transfer)
        return result

    # ---- offload: device -> remote, driven by the write-through chain ----

    def offload_nodes(self, node_ids: Sequence[NodeId]) -> None:
        """Persist a write-through chain, skipping nodes already in the store."""
        for node_id in node_ids:
            transfers = self.cache.tree_core.build_external_linker_offload_transfers(
                node_id
            )
            if transfers is None:
                continue
            if self._skipped_windows:
                skipped = {window.pool_name for window in self._skipped_windows}
                transfers = [t for t in transfers if t.name not in skipped]
            if self.offload_skip_prefix_len:
                transfers = self._drop_offload_skip_prefix(node_id, transfers)
                if transfers is None:
                    continue
            self._offload_node(node_id, transfers)

    @contextmanager
    def skip_offload_prefix(self, length: int):
        """Skip offloading the first ``length`` radix-key units during an insert."""
        self.offload_skip_prefix_len = length
        try:
            yield
        finally:
            self.offload_skip_prefix_len = 0

    def _drop_offload_skip_prefix(
        self, node_id: NodeId, transfers: list[PoolTransfer]
    ) -> Optional[list[PoolTransfer]]:
        info = self.cache.tree_core.collect_path_info([node_id])[0][-1]
        page = self.cache.page_size
        kept = []
        for transfer in transfers:
            first = info.path_end - len(transfer.keys) * page
            drop = min(
                len(transfer.keys),
                max(0, (self.offload_skip_prefix_len - first) // page),
            )
            if drop == len(transfer.keys):
                if transfer.name == PoolName.KV:
                    # The caller delegates storage of this prefix to another writer.
                    # Mark it stored locally to suppress uploads, without a persistence ACK.
                    self.cache.tree_core.mark_external_cache_stored_path(
                        node_id, info.parent_id
                    )
                    return None
                continue
            if drop:
                transfer = replace(
                    transfer,
                    keys=transfer.keys[drop:],
                    device_indices=transfer.device_indices[drop * page :],
                )
            kept.append(transfer)
        return kept

    def _offload_node(self, node_id: NodeId, transfers: list[PoolTransfer]) -> None:
        cache = self.cache
        lock_params = cache.inc_lock_ref(node_id).to_dec_params()
        try:
            queued = self.cache_linker.offload(
                transfers, session_id=getattr(cache, "insert_session_id", None)
            )
        except BaseException:
            cache.dec_lock_ref(node_id, lock_params)
            raise
        if not queued:
            cache.dec_lock_ref(node_id, lock_params)
            return

        cache.tree_core.mark_external_linker_offload_pending(node_id)
        self.pending_offloads.append(
            _PendingOffload(node_id, lock_params, [node_id], time.perf_counter())
        )
        if self.metrics is not None:
            kv = next((t for t in transfers if t.name == PoolName.KV), None)
            self.metrics.increment_linker_offload_tokens(
                len(kv.keys) * cache.page_size if kv is not None else 0
            )
            self.metrics.set_linker_offloads_in_flight(len(self.pending_offloads))

    def replace_pending_offload_node(
        self, ack_id: NodeId, old_node_id: NodeId, new_node_ids: list[NodeId]
    ) -> None:
        for index, pending in enumerate(self.pending_offloads):
            if pending.lock_node_id != ack_id:
                continue
            publish_node_ids = []
            for node_id in pending.publish_node_ids:
                if node_id == old_node_id:
                    publish_node_ids.extend(new_node_ids)
                else:
                    publish_node_ids.append(node_id)
            self.pending_offloads[index] = pending._replace(
                publish_node_ids=publish_node_ids
            )
            return

    def num_completed_offloads(self) -> int:
        return min(
            self.cache_linker.num_completed_offloads(), len(self.pending_offloads)
        )

    def take_completed_offloads(self, finish_count: int) -> list[bool]:
        assert finish_count <= len(self.pending_offloads)
        return [self.cache_linker.pop_completed_offload() for _ in range(finish_count)]

    def commit_completed_offloads(self, successes: Sequence[bool]) -> None:
        assert len(successes) <= len(self.pending_offloads)
        now = time.perf_counter()
        for success in successes:
            pending = self.pending_offloads.pop(0)
            self.cache.tree_core.finish_external_linker_offload(
                pending.publish_node_ids, pending.lock_node_id, success
            )
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)
            if self.metrics is not None:
                self.metrics.observe_linker_offload_duration(now - pending.queued_at)
                if not success:
                    self.metrics.increment_linker_failures("offload")
        if self.metrics is not None and successes:
            self.metrics.set_linker_offloads_in_flight(len(self.pending_offloads))

    def start_layer_wise_loading(self) -> int:
        self.inflight_load_index = self.cache_linker.start_layer_wise_loading()
        return self.inflight_load_index

    def finish_loads(self) -> list[str]:
        """Wait for the loads of the batch that just ran; return the rids whose
        KV did not land, identically on every rank.

        Runs after that batch's forward, so no slot it wrote to has been freed
        or inserted yet. Every rank holds the same ``inflight_load_rids``
        because ``match`` reduces the hit across ranks, so either all ranks or
        none enter the reduction. The verdict is reduced because an MLA dedup
        peer only receives the broadcast and never sees the source's error.
        """
        rids, self.inflight_load_rids = self.inflight_load_rids, []
        if not rids:
            return []
        index, self.inflight_load_index = self.inflight_load_index, -1
        start = time.perf_counter()
        landed = torch.tensor(
            [int(self.cache_linker.finish_layer_wise_loading(index))],
            dtype=torch.int,
        )
        finish_wait = time.perf_counter() - start
        counter = self.cache_linker.layer_done_counter
        forward_wait = (
            counter.pop_blocked_seconds(index)
            if isinstance(counter, LayerWiseLoadCounter)
            else None
        )
        if self.metrics is not None:
            self.metrics.observe_linker_load_waits(forward_wait, finish_wait)
        self.cache._all_reduce_attn_groups(landed, torch.distributed.ReduceOp.MIN)
        loaded_tokens = 0
        for rid in rids:
            indices = self.private_load_indices.pop(rid, None)
            if self.metrics is not None and indices is not None:
                loaded_tokens += len(indices)
        if landed.item():
            if self.metrics is not None:
                self.metrics.increment_linker_load_tokens(loaded_tokens, "layer_wise")
            return []
        logger.error(
            "External linker load failed; aborting %d request(s): %s", len(rids), rids
        )
        if self.metrics is not None:
            self.metrics.increment_linker_failures("load", len(rids))
        return rids

    # ---- lifecycle ----

    def reset(self) -> None:
        self.cache_linker.reset()
        self._clear_state()

    def _clear_state(self) -> None:
        for request, state in list(self.prefetches.items()):
            state.stop_reason = state.stop_reason or "released"
            self._finish_prefetch(request, publish=False)
        self.hit_markers.clear()
        self._clear_protection()
        self.deferred_prefetches.clear()
        self.rejected_prefetches.clear()
        self.reserve_waiting.clear()
        self.reserve_expired.clear()
        self.overbudget_request = None
        self._clear_refusal()
        self.yield_holds()
        self.published_prefetch_ends.clear()
        self.inflight_load_rids.clear()
        self.private_load_indices.clear()
        self.inflight_load_index = -1
        for pending in self.pending_offloads:
            self.cache.tree_core.finish_external_linker_offload(
                pending.publish_node_ids, pending.lock_node_id, False
            )
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)
        self.pending_offloads.clear()
        if self.metrics is not None:
            self.metrics.set_linker_offloads_in_flight(0)

    def release_request(self, request: CacheRequestHandle) -> None:
        rid = request.rid
        self.hit_markers.pop(rid, None)
        self.deferred_prefetches.pop(request, None)
        self.rejected_prefetches.pop(request, None)
        self.reserve_waiting.pop(request, None)
        self.reserve_expired.discard(request)
        if request == self.refused_request:
            self._clear_refusal()
        self._release_hold(request, "released")
        self.published_prefetch_ends.pop(request, None)
        if request == self.protected_continuation:
            self._clear_protection()
        self._cancel_prefetch(request, reason="released")
        # A queued load targets slots the request owns and is about to free.
        # A started one is finished by finish_loads before anything is freed.
        if rid in self.inflight_load_rids and self.cache_linker.cancel_queued_load(rid):
            self.inflight_load_rids.remove(rid)
            self.private_load_indices.pop(rid, None)

    def close(self) -> None:
        self.cache_linker.close()
        self._clear_state()
