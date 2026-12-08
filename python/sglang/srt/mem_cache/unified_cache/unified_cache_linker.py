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
Owned (:mod:`owned_load`) reads before admission like prefetch, into slots the
request keeps like layer-wise.
"""

from __future__ import annotations

import logging
import time
import zlib
from abc import ABC, abstractmethod
from collections import Counter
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
from sglang.srt.mem_cache.unified_cache.owned_load import OwnedLoads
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
    prefetch_async_lookup = False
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

    def submit_lookup(
        self, rid: str, transfers: list[PoolTransfer]
    ) -> Future[list[int]] | None:
        """Submit a non-blocking lookup."""
        logger.warning_once(
            "External linker %s.%s is using the default submit_lookup() "
            "implementation, which calls synchronous lookup(). Override "
            "submit_lookup() to implement actual asynchronous lookup.",
            type(self).__module__,
            type(self).__name__,
        )
        future = Future()
        future.set_result(self.lookup(rid, transfers))
        return future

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
    # With it: device-held pages a renewal finds missing are written back.
    heal_prefix_on_renew = False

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
    hashes: list[str]
    device_hit_len: int
    anchor_node_id: NodeId
    anchor_lock: DecLockRefParams
    lookup_future: Future[list[int]] | None
    component_transfers: list[tuple[TreeComponent, PoolTransfer]]
    load_future: Future[bool] | None = None
    timeout_s: float = 0.0
    wait_started: float | None = None
    discard: bool = False
    # Retries a rejected read still has; see `_RejectedPrefetch`.
    retries_left: int = 0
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


class _PendingOffload(NamedTuple):
    lock_node_id: NodeId
    lock_params: DecLockRefParams
    publish_node_ids: list[NodeId]
    queued_at: float
    # A repair of device-held pages the store had lost: the tree already
    # counts them as stored, so its offload state is not touched.
    heal: bool = False


class UnifiedCacheLinkerWrapper:
    """Drives an external KV store on behalf of one :class:`UnifiedRadixCache`."""

    # Request-owned loads; None outside load_mode "owned".
    owned: Optional[OwnedLoads] = None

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

        self.renew_stats: Counter = Counter()
        self.cache = cache
        self.cache_linker = cache_linker
        self.load_mode = cache_linker.load_mode
        self.prefetch_async_lookup = cache_linker.prefetch_async_lookup
        if self.load_mode in ("prefetch", "owned") and cache.pp_size > 1:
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
        # The request whose insert is walking the tree (draft tail only).
        self.insert_req: Optional[Req] = None
        # Layer-wise mode, per request id: device prefix length its draft
        # window was last checked at, whether its device prefix was renewed,
        # and (lookup log) when it was first matched and what its lookups cost.
        self.layer_tail_checked: dict[str, int] = {}
        self.layer_renewed: set[str] = set()
        self.layer_seen: dict[str, dict[str, float]] = {}
        self.lookup_log_sample = envs.SGLANG_LINKER_OWNED_LOOKUP_LOG_SAMPLE.get()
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

        if self.load_mode == "owned":
            self.owned = OwnedLoads(self)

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

    def draft_tail_capped_key(
        self, key: RadixKey, req: Req, result: MatchResult
    ) -> Optional[RadixKey]:
        """Layer-wise mode: the key to match again with when ``req``'s device
        prefix holds a page of its draft window that was read without draft
        KV. The prefix then stops before that page, on every rank alike, and
        the cap stays on the request for its later matches."""
        tail = self.draft_tail
        if tail is None or self.load_mode != "layer_wise":
            return None
        device_len = result.device_prefix_len
        page = self.cache.page_size
        first = tail.first_page(len(req.full_untruncated_fill_ids))
        if first * page >= device_len or (
            self.layer_tail_checked.get(req.rid, -1) >= device_len
        ):
            return None
        self.layer_tail_checked[req.rid] = device_len
        cap = self.draft_tail_device_cap(req, device_len, result.last_device_node)
        agreed = torch.tensor([device_len if cap is None else cap], dtype=torch.int)
        self.cache._all_reduce_attn_groups(agreed, torch.distributed.ReduceOp.MIN)
        cap = int(agreed.item())
        if cap >= device_len:
            return None
        req.draft_tail_prefix_cap = cap
        tail.stats["device_caps"] += 1
        tail.stats["capped_tokens"] += device_len - cap
        limit = cap if key.limit is None else min(key.limit, cap)
        return RadixKey(
            key.token_ids,
            key.extra_key,
            is_bigram=key.is_bigram,
            limit=limit,
            cache_salt=key.cache_salt,
        )

    def _log_layer_lookup(
        self, req: Req, device: int, hashes: Sequence[str], pages: int, rank_hit: int
    ) -> None:
        """The owned lookup line, for a lookup made by a layer-wise match."""
        sample = self.lookup_log_sample
        sampled = [
            (i, h) for i, h in enumerate(hashes) if zlib.crc32(h.encode()) % sample == 0
        ]
        logger.info(
            "Linker owned lookup: rid=%s how=layer lookup_ms=%.1f prompt=%d device=%d "
            "asked=%d hit=%d rank_hit=%d first_asked=%s first_missing=%s "
            "sampled_hit=%s sampled_missing=%s",
            req.rid,
            self.layer_seen.get(req.rid, {}).get("lookup_s", 0.0) * 1e3,
            len(req.full_untruncated_fill_ids),
            device,
            len(hashes),
            pages,
            rank_hit,
            hashes[0] if hashes else "-",
            hashes[pages] if pages < len(hashes) else "-",
            ",".join([f"{i}:{h}" for i, h in sampled if i < pages][-2:]) or "-",
            ",".join([f"{i}:{h}" for i, h in sampled if i >= pages][:4]) or "-",
        )

    def match(self, key: RadixKey, req: Req, result: MatchResult) -> MatchResult:
        cache = self.cache
        key, _ = key.maybe_to_bigram_view(cache.tree_core.is_eagle)
        page = cache.page_size
        device_hit_len = result.device_prefix_len
        if self.load_mode in ("prefetch", "owned"):
            # Read before admission; a match reports device KV only.
            return result
        seen = None
        if self.lookup_log_sample > 0:
            seen = self.layer_seen.setdefault(req.rid, {"arrived": time.perf_counter()})
        if device_hit_len >= page and req.rid not in self.layer_renewed:
            # As in owned mode: once per request, the store leases of the
            # prefix the device holds are renewed (and healed when enabled).
            self.layer_renewed.add(req.rid)
            began = time.perf_counter()
            self._renew_device_prefix(
                req, device_hit_len // page, result.last_device_node
            )
            if seen is not None:
                seen["renew_s"] = seen.get("renew_s", 0.0) + time.perf_counter() - began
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
        self.set_draft_tail(lookup_transfers, req, device_hit_len)

        # Tail-relative: page 0 of `tail_hashes` is the first uncached page.
        began = time.perf_counter()
        restorable = self.cache_linker.lookup(req.rid, lookup_transfers)
        hit_pages = self._sync_restorable_prefix(
            restorable,
            num_pages=len(tail_hashes),
            device_hit_pages=0,
        )
        self._record_lookup(len(tail_hashes) * page, hit_pages * page)
        if seen is not None:
            seen["lookup_s"] = seen.get("lookup_s", 0.0) + time.perf_counter() - began
            seen["lookups"] = seen.get("lookups", 0.0) + 1
            seen.setdefault("looked", time.perf_counter())
            self._log_layer_lookup(
                req, device_hit_len, tail_hashes, hit_pages, max(restorable or [0])
            )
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

    def prefetch(self, req: Req) -> None:
        """Stage a queued request; publish only after all ranks succeed."""
        if self.owned is not None:
            self.owned.enqueue(req)
            return
        if self.load_mode != "prefetch":
            return
        request = req.cache_request_handle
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
        anchor_node_id = req.last_node
        lookup_future = None
        pages = 0
        if self.prefetch_async_lookup:
            try:
                lookup_future = self.cache_linker.submit_lookup(req.rid, lookups)
            except Exception:
                logger.warning(
                    "External linker prefetch lookup submission failed", exc_info=True
                )
                if self.metrics is not None:
                    self.metrics.increment_linker_failures("lookup")
            accepted = torch.tensor([lookup_future is not None], dtype=torch.int)
            self.cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
            if not accepted.item():
                if lookup_future is not None:
                    lookup_future.cancel()
                return
            self._renew_device_prefix(req, start // page)
        else:
            try:
                restorable = self.cache_linker.lookup(req.rid, lookups)
            except Exception:
                logger.warning("External linker prefetch lookup failed", exc_info=True)
                if self.metrics is not None:
                    self.metrics.increment_linker_failures("lookup")
                restorable = []
            pages = self._prefetch_hit_pages(len(hashes), restorable)
            self._renew_device_prefix(req, start // page)
            if not pages:
                return
        anchor_lock = self.cache.inc_lock_ref(anchor_node_id).to_dec_params()
        state = _ExternalCachePrefetch(
            key=key,
            hashes=hashes,
            device_hit_len=start,
            anchor_node_id=anchor_node_id,
            anchor_lock=anchor_lock,
            lookup_future=lookup_future,
            component_transfers=[],
            timeout_s=self.cache.prefetch_timeout_base
            + len(hashes) * self.cache.prefetch_timeout_per_page,
            retries_left=retries_left,
            is_retry=rejected is not None,
        )
        self.prefetches[request] = state
        if pages:
            self._start_prefetch_load(request, state, pages)
            if state.discard:
                self.check_prefetch_events()

    def check_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        state = self.prefetches.get(request)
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
            future = state.lookup_future or state.load_future
            if future is not None:
                future.cancel()

    def report_continuation(
        self, *, request: CacheRequestHandle, admitted: bool, parked_for_memory: bool
    ) -> None:
        """Admission's verdict on the chunked continuation this pass. One parked
        for lack of memory outranks every speculative read."""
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
        # Cancelled reads free their slots through check_prefetch_events once
        # every rank has stopped writing; each owner gets one retry afterwards.
        for victim, state in self.prefetches.items():
            if not state.discard:
                self._cancel_prefetch(victim)
                self.deferred_prefetches[victim] = None
        self.yield_holds()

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
        if self.protected_continuation is not None or not self.deferred_prefetches:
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
        if self.rejected_prefetches.pop(request, None) is not None:
            self._count_retry("revoked")
        self._release_hold(request, "admitted")

    def _count_retry(self, outcome: str) -> None:
        if self.metrics is not None:
            self.metrics.increment_linker_prefetch_retries(outcome)

    def _hold_prefetch(
        self, request: CacheRequestHandle, node_id: NodeId, num_tokens: int
    ) -> None:
        if self.prefetch_hold_ratio <= 0 or request in self.held_prefetches:
            return
        storage, sub_pool = self.cache.components[
            ComponentType.FULL
        ].storage_and_sub_pool()
        capacity = (
            storage.available_units(sub_pool)
            + self.cache.full_evictable_size()
            + self.cache.full_protected_size()
        )
        if self.held_prefetch_tokens + num_tokens > self.prefetch_hold_ratio * capacity:
            self._count_hold("capped")
            return
        lock = self.cache.inc_lock_ref(node_id).to_dec_params()
        self.held_prefetches[request] = _HeldPrefetch(node_id, lock, num_tokens)
        self.held_prefetch_tokens += num_tokens

    def _release_hold(self, request: CacheRequestHandle, outcome: str) -> None:
        held = self.held_prefetches.pop(request, None)
        if held is not None:
            self.held_prefetch_tokens -= held.num_tokens
            self.cache.dec_lock_ref(held.node_id, held.lock)
            self._count_hold(outcome)

    def _count_hold(self, outcome: str) -> None:
        if self.metrics is not None:
            self.metrics.increment_linker_prefetch_holds(outcome)

    def yield_holds(
        self,
        keep: Optional[CacheRequestHandle] = None,
        need_tokens: Optional[int] = None,
    ) -> None:
        """Admission lacked KV for a request: give back held prefetches so a
        hold never starves the queue.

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

    def yield_holds_for(self, req: Req, chunk_size: Optional[int] = None) -> None:
        """Admission lacked KV for ``req``: give back other requests' holds
        until the pool has room for what it computes next, one chunk at most."""
        need = len(req.full_untruncated_fill_ids) - req.prefix_len
        if chunk_size is not None and chunk_size > 0:
            need = min(need, chunk_size)
        self.yield_holds(keep=req.cache_request_handle, need_tokens=max(need, 0))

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
        if self.owned is not None:
            return self.owned.size(pool)
        return sum(
            len(transfer.device_indices)
            for state in self.prefetches.values()
            for _, transfer in state.component_transfers
            if transfer.name == pool and transfer.device_indices is not None
        )

    def reads_in_flight(self) -> bool:
        """Whether a read issued before admission still owns device slots."""
        return bool(self.prefetches) or (self.owned is not None and self.owned.busy())

    def check_prefetch_events(self) -> None:
        if self.owned is not None:
            self.owned.poll()
            return
        if not self.prefetches:
            return
        if self.prefetch_async_lookup:
            lookup_pending = [
                (request, state)
                for request, state in self.prefetches.items()
                if state.lookup_future is not None
            ]
            if lookup_pending:
                ready = torch.tensor(
                    [state.lookup_future.done() for _, state in lookup_pending],
                    dtype=torch.int,
                )
                self.cache._all_reduce_attn_groups(
                    ready, torch.distributed.ReduceOp.MIN
                )
                for (request, _), done in zip(lookup_pending, ready.tolist()):
                    if done:
                        self._finish_prefetch_lookup(request)
            pending = [
                (request, state)
                for request, state in self.prefetches.items()
                if state.lookup_future is None
            ]
        else:
            pending = list(self.prefetches.items())
        if not pending:
            return
        progress = []
        for _, state in pending:
            future = state.load_future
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

    def _finish_prefetch_lookup(self, request: CacheRequestHandle) -> None:
        state = self.prefetches.get(request)
        if state is None or state.lookup_future is None:
            return
        future = state.lookup_future
        assert future.done()
        try:
            restorable = [] if future.cancelled() else future.result()
        except Exception:
            logger.warning("External linker prefetch lookup failed", exc_info=True)
            if self.metrics is not None:
                self.metrics.increment_linker_failures("lookup")
            restorable = []
        if state.discard:
            restorable = []

        pages = self._prefetch_hit_pages(len(state.hashes), restorable)
        if not pages:
            self._finish_prefetch(request, publish=False)
            return

        state.lookup_future = None
        self._start_prefetch_load(request, state, pages)

    def _prefetch_hit_pages(self, num_pages: int, restorable: list[int]) -> int:
        pages = self._sync_restorable_prefix(
            restorable, num_pages=num_pages, device_hit_pages=0
        )
        page_size = self.cache.page_size
        self._record_lookup(num_pages * page_size, pages * page_size)
        return pages

    def _start_prefetch_load(
        self, request: CacheRequestHandle, state: _ExternalCachePrefetch, pages: int
    ) -> None:
        page = self.cache.page_size
        end = state.device_hit_len + pages * page
        state.key = state.key[:end]
        try:
            for component in self._components:
                transfer = component.build_external_linker_transfer(
                    LinkerTransferPhase.LOAD, None, state.hashes[:pages]
                )
                if transfer is None:
                    break
                state.component_transfers.append((component, transfer))
            if len(state.component_transfers) == len(self._components):
                state.load_future = self.cache_linker.prefetch(
                    [transfer for _, transfer in state.component_transfers]
                )
        except Exception:
            logger.warning("External linker prefetch submission failed", exc_info=True)
            if self.metrics is not None:
                self.metrics.increment_linker_failures("load")
        accepted = torch.tensor([state.load_future is not None], dtype=torch.int)
        self.cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
        if not accepted.item():
            state.stop_reason = "rejected"
            self._cancel_prefetch(request)
            if state.retries_left > 0:
                self.rejected_prefetches[request] = _RejectedPrefetch(
                    pages * page, state.retries_left - 1
                )
                self.deferred_prefetches[request] = None
            elif state.is_retry:
                self._count_retry("exhausted")

    def _finish_prefetch(self, request: CacheRequestHandle, *, publish: bool) -> None:
        state = self.prefetches.pop(request, None)
        if state is None:
            return
        # Event polling or reset/close has quiesced the active backend operation.
        for future in (state.lookup_future, state.load_future):
            if future is not None:
                assert future.done()
        end = len(state.key)
        if self.metrics is not None:
            outcome = "published" if publish else (state.stop_reason or "failed")
            self.metrics.increment_linker_prefetch_requests(outcome)
        try:
            if not publish:
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT, None, state.component_transfers, end
                )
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
            if self.metrics is not None:
                self.metrics.increment_linker_load_tokens(len(full), "prefetch")
        finally:
            self.cache.dec_lock_ref(state.anchor_node_id, state.anchor_lock)

    def _renew_device_prefix(
        self, req: Req, device_pages: int, node: Optional[NodeId] = None
    ) -> None:
        """Renew the store leases of the prefix the device holds for ``req``.

        Lookups probe only what the device lacks, so without this the head of a
        chain keeps the oldest lease in the store and is evicted before its
        tail, which then cannot be restored.
        """
        if not device_pages or not self.cache_linker.renew_prefix_on_lookup:
            return
        cache = self.cache
        # The match itself calls this before the request's last_node is set.
        node = req.last_node if node is None else node
        hashes = (
            cache.get_prefix_hash_values(node) + cache.tree_core.get_hash_values(node)
        )[:device_pages]
        if len(hashes) < device_pages:
            return
        transfers = [
            c.build_external_linker_transfer(LinkerTransferPhase.LOOKUP, None, hashes)
            for c in self._components
        ]
        if any(t is None for t in transfers):
            return
        self.set_draft_tail(transfers, req, 0)
        present = None
        try:
            present = self.cache_linker.renew(transfers)
        except Exception:
            logger.warning("External linker prefix renewal failed", exc_info=True)
            if self.metrics is not None:
                self.metrics.increment_linker_failures("renew")
        if not isinstance(present, int):
            present = device_pages
        if self.cache_linker.heal_prefix_on_renew:
            # A repair takes a tree lock and an offload slot, so every rank of
            # the attention group acts on the same answer.
            agreed = torch.tensor([present], dtype=torch.int)
            cache._all_reduce_attn_groups(agreed, torch.distributed.ReduceOp.MIN)
            present = int(agreed.item())
        # How much of what the device holds the store has lost: the part a
        # later lookup from the head of the chain could not restore.
        self.renew_stats["requests"] += 1
        self.renew_stats["pages"] += device_pages
        if present < device_pages:
            self.renew_stats["broken_requests"] += 1
            self.renew_stats["missing_pages"] += device_pages - present
            if self.cache_linker.heal_prefix_on_renew:
                self._heal_device_prefix(req, hashes, present, device_pages, node)

    def _heal_device_prefix(
        self,
        req: Req,
        hashes: Sequence[str],
        present: int,
        device_pages: int,
        node: Optional[NodeId] = None,
    ) -> None:
        """Write back the device-held pages from ``present`` on that the store
        no longer has. The tree marks a stored node once and never offers it
        again, so the write is built from the request's own prefix; the put
        path skips every page the store still holds."""
        if len(self._components) != 1:
            # Window and state pools keep their own slots; not covered.
            return
        cache = self.cache
        page = cache.page_size
        node = req.last_node if node is None else node
        indices = cache.path_device_indices(node)
        if len(indices) < device_pages * page:
            return
        transfer = PoolTransfer(
            name=PoolName.KV,
            device_indices=indices[present * page : device_pages * page].to(
                torch.int64
            ),
            keys=list(hashes[present:device_pages]),
        )
        self.set_draft_tail([transfer], req, present * page)
        # The pages stay on the device until the write has been acknowledged.
        lock_params = cache.inc_lock_ref(node).to_dec_params()
        try:
            queued = self.cache_linker.offload([transfer])
        except BaseException:
            cache.dec_lock_ref(node, lock_params)
            raise
        if not queued:
            cache.dec_lock_ref(node, lock_params)
            return
        self.pending_offloads.append(
            _PendingOffload(node, lock_params, [], time.perf_counter(), heal=True)
        )
        self.renew_stats["heal_writes"] += 1
        self.renew_stats["heal_pages"] += device_pages - present
        if self.metrics is not None:
            self.metrics.increment_linker_offload_tokens(
                (device_pages - present) * page
            )
            self.metrics.set_linker_offloads_in_flight(len(self.pending_offloads))

    # ---- draft tail: draft KV kept for the last window of a prompt ----

    @property
    def draft_tail(self):
        return getattr(self.cache_linker, "draft_tail", None)

    def set_draft_tail(
        self, transfers: Sequence[PoolTransfer], req: Optional[Req], first_token: int
    ) -> int:
        """Tell the store which pages of these transfers, a span starting at
        ``first_token``, need draft KV for ``req``; returns the first one."""
        tail = self.draft_tail
        if tail is None:
            return 0
        prompt = len(req.full_untruncated_fill_ids) if req is not None else None
        first = 0
        for transfer in transfers:
            if transfer.name == PoolName.KV and transfer.keys:
                first = tail.tail_from(prompt, first_token, len(transfer.keys))
                transfer.tail_from = first
        return first

    def _kv_pages(self, device_indices: torch.Tensor) -> list[int]:
        page = self.cache.page_size
        return (device_indices[::page] // page).tolist()

    def begin_insert(self, req: Req, values: torch.Tensor) -> None:
        """An insert of ``req``'s record ``values`` (slot per token, from the
        prompt's start) is about to walk the tree."""
        tail = self.draft_tail
        if tail is None:
            return
        self.insert_req = req
        if not tail.missing:
            return
        # The pages this request computed carry their draft KV; the ones it
        # took from the tree or loaded keep what they had.
        page = self.cache.page_size
        loaded_end = 0
        if getattr(req, "storage_hit_start", None) is not None:
            loaded_end = req.storage_hit_start + (req.storage_hit_length or 0)
        first = -(-max(req.kv.cache_protected_len, loaded_end) // page) * page
        if first < len(values):
            tail.mark_computed(self._kv_pages(values[first:]))

    def end_insert(self) -> None:
        self.insert_req = None

    def draft_tail_device_cap(
        self, req: Req, device_len: int, node: Optional[NodeId] = None
    ) -> Optional[int]:
        """Where ``req``'s device prefix has to stop because a page of its
        draft window was read without draft KV; None when it is whole."""
        tail = self.draft_tail
        if tail is None or not tail.missing:
            return None
        page = self.cache.page_size
        first = tail.first_page(len(req.full_untruncated_fill_ids))
        if first * page >= device_len:
            return None
        slots = self.cache.path_device_indices(req.last_node if node is None else node)
        window = slots[first * page : device_len // page * page]
        missing = tail.first_missing(self._kv_pages(window))
        return None if missing is None else (first + missing) * page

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
        mask = torch.zeros(num_pages + 1, dtype=torch.int)
        for pages in restorable:
            if device_hit_pages < pages <= num_pages:
                mask[pages] = 1
        self.cache._all_reduce_attn_groups(mask, torch.distributed.ReduceOp.MIN)
        common = mask.nonzero()
        if common.numel() == 0:
            return 0
        return int(common[-1].item())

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
        # Draft KV is read for the request's last window only; the pages read
        # without it are remembered by their slots.
        first_tail = self.set_draft_tail(
            [transfer for _, transfer in component_transfers], req, device_hit_len
        )
        if self.draft_tail is not None:
            self.draft_tail.mark_loaded(
                self._kv_pages(full_transfer.device_indices), first_tail
            )
        seen = self.layer_seen.pop(req.rid, None)
        if seen is not None:
            now, t0 = time.perf_counter(), seen["arrived"]
            logger.info(
                "Linker owned admit: rid=%s room=%s prompt=%d device=%d store=%d "
                "path=layer planned=0.000 looked=%s issued=%.3f landed=- admitted=%.3f "
                "lookups=%d lookup_ms=%.1f renew_ms=%.1f gate_refusals=0",
                req.rid,
                getattr(req, "bootstrap_room", None),
                len(req.full_untruncated_fill_ids),
                device_hit_len,
                len(tail_hashes) * cache.page_size,
                f"{seen['looked'] - t0:.3f}" if "looked" in seen else "-",
                now - t0,
                now - t0,
                int(seen.get("lookups", 0)),
                seen.get("lookup_s", 0.0) * 1e3,
                seen.get("renew_s", 0.0) * 1e3,
            )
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

    def _set_offload_draft_tail(
        self, node_id: NodeId, transfers: list[PoolTransfer]
    ) -> None:
        """Draft KV is written for the pages of the node that lie in the
        inserting request's last window, and never from rows that hold none."""
        tail = self.draft_tail
        kv = next((t for t in transfers if t.name == PoolName.KV), None)
        if tail is None or kv is None or not kv.keys:
            return
        page = self.cache.page_size
        info = self.cache.tree_core.collect_path_info([node_id])[0][-1]
        first = self.set_draft_tail(
            transfers, self.insert_req, info.path_end - len(kv.keys) * page
        )
        if tail.missing and first < len(kv.keys):
            kv_pages = self._kv_pages(kv.device_indices[first * page :])
            holes = [i for i, kv_page in enumerate(kv_pages) if kv_page in tail.missing]
            if holes:
                tail.stats["offload_pages_without_draft"] += len(holes)
                first += holes[-1] + 1
                kv.tail_from = first
        tail.stats["offload_pages"] += len(kv.keys)
        tail.stats["offload_draft_pages"] += len(kv.keys) - first

    def _offload_node(self, node_id: NodeId, transfers: list[PoolTransfer]) -> None:
        cache = self.cache
        self._set_offload_draft_tail(node_id, transfers)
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
            if pending.lock_node_id != ack_id or pending.heal:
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
            if pending.heal:
                self.renew_stats["heal_done" if success else "heal_failed"] += 1
            else:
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
        if self.owned is not None:
            # Owned loads landed before admission; the batch that took them
            # has built its inputs, so the references can go.
            for rid in self.owned.take_committed_rids():
                self.private_load_indices.pop(rid, None)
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
        if self.owned is not None:
            self.owned.clear()
        self.hit_markers.clear()
        self._clear_protection()
        self.deferred_prefetches.clear()
        self.rejected_prefetches.clear()
        self.yield_holds()
        self.published_prefetch_ends.clear()
        self.inflight_load_rids.clear()
        self.private_load_indices.clear()
        self.inflight_load_index = -1
        for pending in self.pending_offloads:
            if not pending.heal:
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
        self.layer_tail_checked.pop(rid, None)
        self.layer_renewed.discard(rid)
        self.layer_seen.pop(rid, None)
        self.deferred_prefetches.pop(request, None)
        self.rejected_prefetches.pop(request, None)
        self._release_hold(request, "released")
        self.published_prefetch_ends.pop(request, None)
        if request == self.protected_continuation:
            self._clear_protection()
        self._cancel_prefetch(request, reason="released")
        if self.owned is not None:
            self.owned.release(request)
        # A queued load targets slots the request owns and is about to free.
        # A started one is finished by finish_loads before anything is freed.
        if rid in self.inflight_load_rids and self.cache_linker.cancel_queued_load(rid):
            self.inflight_load_rids.remove(rid)
            self.private_load_indices.pop(rid, None)

    def close(self) -> None:
        self.cache_linker.close()
        self._clear_state()
