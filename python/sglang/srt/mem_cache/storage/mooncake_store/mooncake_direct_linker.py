from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import random
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import replace
from queue import Empty, Queue

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.unified_cache.draft_store_tail import (
    DraftStoreTail,
    draft_sliding_window,
)
from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    UnifiedCacheLinker,
)
from sglang.srt.runtime_context import (
    get_model,
    get_parallel,
)
from sglang.srt.utils import freeze_gc, get_device_module

logger = logging.getLogger(__name__)
device_module = get_device_module()

DEFAULT_LOAD_LAYER_GROUP = 8
DEFAULT_LOAD_THREADS = 4


def _storage_suffix(
    *, rank_replicated: bool, tp_rank: int, attn_cp_rank: int, pp_rank: int
) -> str:
    parts = []
    if not rank_replicated:
        parts.append(f"tp{tp_rank}")
    parts.extend((f"cp{attn_cp_rank}", f"pp{pp_rank}"))
    return "_".join(parts)


_LEASE_RENEW_ATTEMPTS = 4


def _shared_pool_suffix(
    *,
    tp_shared: bool,
    tp_rank: int,
    attn_cp_rank: int,
    pp_rank: int,
    dcp_sharded: bool,
    dcp_size: int,
    dcp_rank: int,
) -> str:
    """Key suffix for a pool whose pages are byte-identical across attention TP.
    The versioned shared term keeps it from aliasing an older per-rank object."""
    parts = ["tpshared_v1" if tp_shared else f"tp{tp_rank}"]
    if dcp_sharded:
        parts.append(f"dcp{dcp_size}r{dcp_rank}")
    parts.extend((f"cp{attn_cp_rank}", f"pp{pp_rank}"))
    return "_".join(parts)


def _storage_sharing(
    pools,
    *,
    rank_replicated: bool,
    tp_rank: int,
    tp_size: int,
    attn_cp_rank: int,
    pp_rank: int,
    offload_owner: bool,
    dcp_size: int,
    dcp_rank: int,
):
    """Per-pool key suffixes and the pools this rank offloads. A pool replicated
    across attention TP is written by TP rank 0 (or the first DCP block) only."""
    dcp_sharded = {name for name, pool in pools.items() if pool.dcp_sharded}
    tp_shared = {
        name
        for name, pool in pools.items()
        if not rank_replicated and tp_size > 1 and pool.tp_replicated
    }
    suffixes = {
        name: _shared_pool_suffix(
            tp_shared=name in tp_shared,
            tp_rank=tp_rank,
            attn_cp_rank=attn_cp_rank,
            pp_rank=pp_rank,
            dcp_sharded=name in dcp_sharded,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
        for name in tp_shared | dcp_sharded
    }
    offload_pools = {
        name
        for name in pools
        if offload_owner
        and (
            name not in tp_shared or tp_rank < (dcp_size if name in dcp_sharded else 1)
        )
    }
    return suffixes, offload_pools, tp_shared


class _DeviceBytes:
    """A device address range as a `__cuda_array_interface__` object."""

    def __init__(self, ptr: int, size: int):
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 2,
        }


def _bytes_at(ptr: int, size: int, device: torch.device) -> torch.Tensor:
    """The `size` bytes at address `ptr` of `device`, without a copy on a GPU."""
    if device.type == "cuda":
        return torch.as_tensor(_DeviceBytes(ptr, size), device=device)
    return torch.frombuffer(ctypes.string_at(ptr, size), dtype=torch.uint8)


def _page_pack_layout(
    pools, pool_suffixes, storage_suffix: str, split: bool = False, apart=()
):
    """Pools that share a page's Mooncake object, the object's key suffix,
    each pool's byte offset inside the page, and the size of the first object
    when the page is stored as two (0: one object). Pools in ``apart`` keep
    their own object per page.

    The store allocator rounds every object up to a size bin (a 4-bit mantissa
    times a power of two), so one object per page wastes less than one per
    pool. With ``split`` the page is cut at the largest bin that fits, so only
    the small second object rounds up.
    """
    members = [
        name
        for name, pool in pools.items()
        if pool.indices_from_pool == PoolName.KV
        and name not in pool_suffixes
        and name not in apart
        and pool.packed
    ]
    if len(members) < 2:
        return (), "", {}, 0
    names = "-".join("k" if name == PoolName.KV else str(name) for name in members)
    offsets, offset = {}, 0
    for name in members:
        offsets[name] = offset
        offset += sum(size for group in pools[name].buffer_meta for _, _, size in group)
    shift = max(0, offset.bit_length() - 4)
    head = (offset >> shift) << shift
    if not split or head == offset:
        return tuple(members), f"_{storage_suffix}_pack1_{names}", offsets, 0
    return tuple(members), f"_{storage_suffix}_pack1s{head}_{names}", offsets, head


class MooncakeDirectLinker(UnifiedCacheLinker):
    # Without read workers `prefetch()` reads run on the load thread.
    lookup_thread: threading.Thread | None = None
    read_threads = 1
    read_verify_bytes = 0
    read_faults: dict = {}
    _verify_scratch: torch.Tensor | None = None
    _verify_lock = threading.Lock()
    read_workers: tuple[threading.Thread, ...] | list[threading.Thread] = ()

    def __init__(
        self,
        server_args,
        params: CacheInitParams,
        *,
        components,
        extra_config=None,
        storage=None,
        forward_stream=None,
    ):
        self.forward_stream = forward_stream
        self.page_size = params.page_size
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        self.pool_group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=self.page_size,
            params=params,
            components=components,
        )
        self.pools = self.pool_group.entry_map
        self.num_layers = self.pool_group.num_layers

        tp_rank = 0
        tp_size = get_parallel().tp_size
        tp_group = params.attn_tp_cache_group or params.tp_cache_group
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            tp_rank = torch.distributed.get_rank(group=tp_group)
            tp_size = torch.distributed.get_world_size(group=tp_group)
        rank_replicated = self.pool_group.rank_replicated
        self.offload_owner = not rank_replicated or tp_rank == 0
        extra_config = deepcopy(extra_config or {})
        self.load_layer_group = max(
            1,
            int(extra_config.get("linker_load_layer_group", DEFAULT_LOAD_LAYER_GROUP)),
        )
        self.load_threads = max(
            1, int(extra_config.get("linker_load_threads", DEFAULT_LOAD_THREADS))
        )
        self.load_mode = extra_config.pop("load_mode", "layer_wise")
        # Whole-prefix reads (`prefetch()`) that run at once, one request per
        # thread. 1 keeps them on the load thread, one after another.
        self.read_threads = max(1, int(extra_config.get("linker_read_threads", 1)))
        self.prefetch_async_lookup = extra_config.pop("prefetch_async_lookup", False)
        # On a lookup, also probe the pages the device already holds, so the
        # head of a chain never has an older lease than its tail.
        self.renew_prefix_on_lookup = bool(
            extra_config.pop("renew_prefix_on_lookup", False)
        )
        # With it: write back device-held pages a renewal finds missing.
        self.heal_prefix_on_renew = bool(
            extra_config.pop("heal_prefix_on_renew", False)
        )
        # Keep the draft KV of a page in the store only for the last
        # `draft_tail_tokens` tokens of each prompt (0: for every page). See
        # draft_store_tail.py.
        draft_tail_tokens = int(extra_config.pop("draft_tail_tokens", 0) or 0)
        self.draft_tail = None
        # SGLANG_DSPARK_PREFILL_DRAFT_KV_TAIL_POOL: the draft pool's page table.
        draft_tail_pages = (
            getattr(self.pools[PoolName.DRAFT].device_pool, "draft_tail_pages", None)
            if PoolName.DRAFT in self.pools
            else None
        )
        if draft_tail_pages is None and PoolName.DRAFT in self.pools:
            from sglang.srt.speculative.dspark_components.dspark_prefill_draft_pages import (
                prefill_draft_tail_pool_enabled,
            )

            if prefill_draft_tail_pool_enabled(
                getattr(server_args, "disaggregation_mode", None)
            ):
                raise ValueError(
                    "SGLANG_DSPARK_PREFILL_DRAFT_KV_TAIL_POOL=1, but the draft "
                    "KV pool the linker was given has no page table."
                )
        if draft_tail_pages is not None and (
            draft_tail_tokens != draft_tail_pages.window
        ):
            raise ValueError(
                "The prefill draft KV tail pool keeps draft KV for the last "
                f"{draft_tail_pages.window} tokens of a prompt; the linker needs "
                f"draft_tail_tokens={draft_tail_pages.window}, got {draft_tail_tokens}."
            )
        if draft_tail_tokens:
            if self.load_mode != "owned":
                raise ValueError("draft_tail_tokens requires load_mode 'owned'.")
            if PoolName.DRAFT not in self.pools:
                raise ValueError("draft_tail_tokens requires a sidecar draft KV pool.")
            window = draft_sliding_window(
                getattr(server_args, "speculative_draft_model_path", None)
            )
            if window is not None and draft_tail_tokens < window:
                raise ValueError(
                    f"draft_tail_tokens={draft_tail_tokens} is below the draft "
                    f"model's sliding window of {window} tokens."
                )
            self.draft_tail = DraftStoreTail(
                draft_tail_tokens, self.page_size, pages=draft_tail_pages
            )
            logger.info(
                "Mooncake direct linker draft tail: draft KV stored for the last "
                "%d tokens of a prompt (draft window %s)",
                draft_tail_tokens,
                window,
            )
        # Store the pools of a page as one object instead of one per pool.
        pack_page_objects = bool(extra_config.pop("pack_page_objects", False))
        # With it: two objects per page, cut where the allocator wastes least.
        pack_page_split = bool(extra_config.pop("pack_page_split", False))
        # TODO: unlike `HiCacheController._generate_storage_config`, this sets no
        # `dp_rank`. Aligning the storage-config producers changes persisted
        # storage keys, so it waits for a storage-key format change.
        storage_config = HiCacheStorageConfig(
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=params.pp_rank,
            pp_size=params.pp_size,
            attn_cp_rank=params.attn_cp_rank,
            attn_cp_size=params.attn_cp_size,
            is_mla_model=rank_replicated,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name=get_model().model_path,
            extra_config=extra_config,
        )
        if storage is None:
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeStore,
            )

            self.storage = MooncakeStore(storage_config, mem_pool=None)
        else:
            self.storage = storage
        self.storage.mem_pool_host = self.pool_group
        self.storage.registered_pools = self.pools
        self.storage.tail_pools = (PoolName.DRAFT,) if self.draft_tail else ()
        storage_suffix = _storage_suffix(
            rank_replicated=rank_replicated,
            tp_rank=tp_rank,
            attn_cp_rank=params.attn_cp_rank,
            pp_rank=params.pp_rank,
        )
        self.storage.mla_suffix = storage_suffix
        self.storage.mha_suffix = storage_suffix
        self.storage.pool_suffixes, self.offload_pools, tp_shared = _storage_sharing(
            self.pools,
            rank_replicated=rank_replicated,
            tp_rank=tp_rank,
            tp_size=tp_size,
            attn_cp_rank=params.attn_cp_rank,
            pp_rank=params.pp_rank,
            offload_owner=self.offload_owner,
            dcp_size=get_parallel().attn_dcp_size,
            dcp_rank=get_parallel().attn_dcp_rank,
        )
        (
            self.storage.page_pack_pools,
            self.storage.page_pack_suffix,
            self.page_pack_offsets,
            self.storage.page_pack_head,
        ) = (
            _page_pack_layout(
                self.pools,
                self.storage.pool_suffixes,
                storage_suffix,
                split=pack_page_split,
                apart=self.storage.tail_pools,
            )
            if pack_page_objects
            else ((), "", {}, 0)
        )
        if pack_page_objects:
            logger.info(
                "Mooncake direct linker page packing: pools=%s suffix=%s "
                "offsets=%s first_object_bytes=%d",
                list(self.storage.page_pack_pools),
                self.storage.page_pack_suffix,
                self.page_pack_offsets,
                self.storage.page_pack_head,
            )
        logger.info(
            "Mooncake direct linker storage topology: "
            "rank_replicated=%s, tp_rank=%d/%d, offload_owner=%s, suffix=%s, "
            "tp_shared=%s, offload_pools=%s",
            rank_replicated,
            tp_rank,
            tp_size,
            self.offload_owner,
            storage_suffix,
            sorted(tp_shared),
            sorted(self.offload_pools),
        )

        self.register_buffers()
        self.mla_broadcaster = None
        self.tp_group = tp_group
        self.broadcast_loads = {}
        if (
            self.load_mode == "layer_wise"
            and server_args.enable_linker_mla_dedup
            and rank_replicated
            and tp_size > 1
        ):
            self.mla_broadcaster = LinkerMLADedupBroadcaster.build(
                self.pool_group, params.tp_cache_group, params.attn_tp_cache_group
            )
            logger.info(
                "MLA linker rank-0 loading enabled: tp_rank=%d/%d", tp_rank, tp_size
            )
        self.layer_done_counter = LayerWiseLoadCounter(
            self.num_layers,
            self._broadcast_loaded_layers if self.mla_broadcaster else None,
        )
        self.pending_loads: dict[str, list[PoolTransfer]] = {}
        self.gc_frozen = False
        self.lookup_queue: Queue[
            tuple[Future[list[int]], str, list[PoolTransfer]] | None
        ] = Queue()
        self.load_queue: Queue[
            tuple[int, dict[str, list[PoolTransfer]], object]
            | tuple[Future[bool], list[PoolTransfer], object]
            | None
        ] = Queue()
        self.offload_queue: Queue[
            tuple[list[PoolTransfer], int, list[object], str | None] | None
        ] = Queue()
        self.offload_results: Queue[bool] = Queue()
        self.stats = {"lookup": 0, "load": 0, "offload": 0, "renew": 0}
        # Debug: make whole-prefix reads fail on purpose, see `_fault`.
        self.read_faults = json.loads(envs.SGLANG_LINKER_READ_FAULTS.get() or "{}")
        self._fault_rng = random.Random(tp_rank)
        if self.read_faults:
            logger.warning("Mooncake linker read faults ON: %s", self.read_faults)
            self.stats.update(
                {f"fault_{name}": 0 for name in ("refuse", "fail", "delay")}
            )
        # Debug: compare every whole-prefix read with a second, serial read.
        self.read_verify_bytes = envs.SGLANG_LINKER_READ_VERIFY_MB.get() << 20
        if self.read_verify_bytes:
            self.stats.update(verify_ok=0, verify_failed=0, verify_bytes=0)
        self.load_io_executor = ThreadPoolExecutor(
            self.load_threads, thread_name_prefix=f"mooncake-load-io-tp{tp_rank}"
        )
        self.lookup_thread: threading.Thread | None = None
        if self.load_mode in ("prefetch", "owned") and self.prefetch_async_lookup:
            self.lookup_thread = threading.Thread(
                target=self.lookup_thread_func,
                daemon=True,
                name=f"mooncake-lookup-tp{tp_rank}",
            )
            self.lookup_thread.start()
        self.load_thread = threading.Thread(
            target=self.load_thread_func,
            daemon=True,
            name=f"mooncake-load-tp{tp_rank}",
        )
        self.load_thread.start()
        # Each read writes only its own request's slots, so reads of different
        # requests need no order between them.
        self.read_queue: Queue[tuple[Future[bool], list[PoolTransfer], object] | None]
        self.read_queue = Queue()
        self.read_workers = [
            threading.Thread(
                target=self.load_thread_func,
                args=(self.read_queue,),
                daemon=True,
                name=f"mooncake-read-tp{tp_rank}-{index}",
            )
            for index in range(self.read_threads if self.read_threads > 1 else 0)
        ]
        for worker in self.read_workers:
            worker.start()
        self.offload_thread = threading.Thread(
            target=self.offload_thread_func,
            daemon=True,
            name=f"mooncake-offload-tp{tp_rank}",
        )
        self.offload_thread.start()

    def register_buffers(self) -> None:
        seen = set()
        for pool in self.pools.values():
            for buffer in pool.get_hybrid_pool_buffer():
                storage = buffer.untyped_storage()
                allocation = (int(storage.data_ptr()), int(storage.nbytes()))
                if allocation in seen:
                    continue
                seen.add(allocation)
                result = self.storage.store.register_buffer(*allocation)
                if result not in (0, None):
                    raise RuntimeError(
                        "Failed to register GPU KV buffer with Mooncake, "
                        f"error code: {result}."
                    )

    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        expanded = self.pool_group.resolve_transfers(transfers)
        if not expanded:
            return []
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        page_keys = list(kv.keys)
        if not page_keys:
            return []
        result = self.storage.batch_exists_v2(page_keys, expanded)
        restorable = result.restorable_prefix_pages or []
        self.stats["lookup"] += 1
        if restorable:
            logger.info(
                "Mooncake direct linker lookup hit: rid=%s pages=%d candidates=%d",
                rid,
                restorable[-1],
                len(restorable),
            )
        return restorable

    def submit_lookup(
        self, rid: str, transfers: list[PoolTransfer]
    ) -> Future[list[int]] | None:
        if self.lookup_thread is None or not self.lookup_thread.is_alive():
            return None
        future = Future()
        self.lookup_queue.put((future, rid, list(transfers)))
        return future

    def _tail_only(self, expanded: list[PoolTransfer]) -> list[PoolTransfer]:
        """Cut the transfers of tail-only pools down to the pages they are
        stored for (a read or a write; an exists query keeps its page list)."""
        if getattr(self, "draft_tail", None) is None:
            return expanded
        kept = []
        for transfer in expanded:
            if transfer.name in self.storage.tail_pools:
                if transfer.tail_from is None:
                    raise ValueError(
                        f"Transfer of tail-only pool {transfer.name} has no tail."
                    )
                first = min(len(transfer.keys), max(0, transfer.tail_from))
                if first == len(transfer.keys):
                    continue
                per_page = len(transfer.host_indices) // len(transfer.keys)
                transfer = replace(
                    transfer,
                    keys=transfer.keys[first:],
                    host_indices=transfer.host_indices[first * per_page :],
                    tail_from=0,
                )
            kept.append(transfer)
        return kept

    def renew(self, transfers: list[PoolTransfer]) -> int | None:
        """Renew the leases of these pages; returns how many leading pages the
        store still holds (None when nothing was asked)."""
        expanded = self.pool_group.resolve_transfers(transfers)
        kv = next((t for t in transfers if t.name == PoolName.KV), None)
        if not expanded or kv is None or not kv.keys:
            return None
        result = self.storage.batch_exists_v2(list(kv.keys), expanded)
        self.stats["renew"] += 1
        if result is None:
            return None
        return max(result.restorable_prefix_pages or [0])

    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        # Query establishes a boundary at which every component is restorable;
        # insert then removes pages already resident in L1. Loading is therefore
        # intentionally partial and may contain only a side pool such as SWA.
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        if rid in self.pending_loads:
            raise RuntimeError(f"Mooncake load for rid={rid} is already queued.")
        self.pending_loads[rid] = expanded
        return True

    def prefetch(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        # "owned" reads the same way, into slots its request keeps.
        if self.load_mode not in ("prefetch", "owned"):
            return None
        readers = self.read_workers or [self.load_thread]
        if not all(reader.is_alive() for reader in readers):
            return None
        if self._fault("refuse"):
            return None
        expanded = self._tail_only(
            self.pool_group.resolve_transfers(
                transfers, allow_partial=True, allow_missing_kv=True
            )
        )
        if not expanded:
            return None
        self.freeze_gc_once()
        ready = self.record_transfer_ready()
        future = Future()
        queue = self.read_queue if self.read_workers else self.load_queue
        queue.put((future, expanded, ready))
        return future

    def _fault(self, name: str) -> bool:
        """Fault injection for tests on hardware (SGLANG_LINKER_READ_FAULTS, a
        JSON object): "refuse" = share of reads `prefetch()` refuses, "fail" =
        share that end as failed, "delay" = share that sleep "delay_s" seconds
        before reading. Each rank draws on its own."""
        share = self.read_faults.get(name, 0) if self.read_faults else 0
        if not share:
            return False
        with self._verify_lock:
            hit = self._fault_rng.random() < share
            if hit:
                self.stats[f"fault_{name}"] += 1
        return hit

    def load_all_layers(self, transfers: list[PoolTransfer]) -> bool:
        if self._fault("delay"):
            time.sleep(float(self.read_faults.get("delay_s", 5.0)))
        if self._fault("fail"):
            return False
        # What the debug byte compare reads again: (pool, keys, ptrs, sizes).
        checks = []
        packed_pools = getattr(self.storage, "page_pack_pools", ())
        packed = [t for t in transfers if t.name in packed_pools]
        # Require every byte of every page object, including short reads.
        if packed and not all(self.storage._page_pack_io(packed, False, None)):
            return False
        if packed and self.read_verify_bytes:
            # The page objects again, with the addresses the read above used.
            page_keys = list(packed[0].keys)
            keys, _ = self.storage._get_hybrid_page_component_keys(page_keys, packed[0])
            ptrs, sizes = self.storage.page_pack_meta(
                packed, list(range(len(page_keys)))
            )
            checks.append((packed[0].name, self.storage._tag_keys(keys), ptrs, sizes))
        for transfer in transfers:
            if transfer.name in packed_pools:
                continue
            keys, multiplier = self.storage._get_hybrid_page_component_keys(
                list(transfer.keys), transfer
            )
            keys = self.storage._tag_keys(keys)
            ptrs, sizes = self.storage._build_pool_buffer_meta(
                self.pools[transfer.name],
                transfer.host_indices,
                keys,
                multiplier,
                None,
            )
            received = self.storage._get_batch_zero_copy_impl(keys, ptrs, sizes)
            # Require every byte of every layer, including short reads.
            if list(received) != [sum(s) if isinstance(s, list) else s for s in sizes]:
                return False
            if self.read_verify_bytes:
                checks.append((transfer.name, keys, ptrs, sizes))
        # The compare is slow: it runs only after every read of the request
        # has landed, never between the reads it checks.
        return all(self._verify_read(*check) for check in checks)

    def _verify_read(self, name: PoolName, keys, ptrs, sizes) -> bool:
        """Debug check for reads that run at once: read the same objects
        again, one read at a time, into a scratch buffer and compare every byte
        with what the first read left in the request's slots."""
        device = self.pools[name].components[0][0].device
        with self._verify_lock:
            if self._verify_scratch is None:
                self._verify_scratch = torch.empty(
                    self.read_verify_bytes, dtype=torch.uint8, device=device
                )
                self.storage.register_buffer(self._verify_scratch)
            scratch = self._verify_scratch
            base = scratch.data_ptr()
            start = 0
            while start < len(keys):
                # As many objects as fit the scratch buffer per store call.
                end, used, scratch_ptrs = start, 0, []
                while end < len(keys):
                    parts = sizes[end] if isinstance(sizes[end], list) else [sizes[end]]
                    if used + sum(parts) > scratch.numel() and end > start:
                        break
                    if sum(parts) > scratch.numel():
                        raise RuntimeError(
                            "SGLANG_LINKER_READ_VERIFY_MB is smaller than one object"
                        )
                    offsets = []
                    for part in parts:
                        offsets.append(base + used)
                        used += part
                    scratch_ptrs.append(
                        offsets if isinstance(sizes[end], list) else offsets[0]
                    )
                    end += 1
                chunk_sizes = sizes[start:end]
                received = self.storage._get_batch_zero_copy_impl(
                    keys[start:end], scratch_ptrs, chunk_sizes
                )
                expected = [sum(x) if isinstance(x, list) else x for x in chunk_sizes]
                if list(received) != expected:
                    logger.error("Mooncake read verify: the second read was short")
                    self.stats["verify_failed"] += 1
                    return False
                differing = torch.zeros((), dtype=torch.int64, device=device)
                for key_ptrs, key_scratch, key_sizes in zip(
                    ptrs[start:end], scratch_ptrs, chunk_sizes
                ):
                    if not isinstance(key_sizes, list):
                        key_ptrs, key_scratch, key_sizes = (
                            [key_ptrs],
                            [key_scratch],
                            [key_sizes],
                        )
                    for ptr, scratch_ptr, size in zip(key_ptrs, key_scratch, key_sizes):
                        landed = _bytes_at(ptr, size, device)
                        offset = scratch_ptr - base
                        differing += (landed != scratch[offset : offset + size]).sum()
                if differing.item():
                    logger.error(
                        "Mooncake read verify: %d bytes differ in %d objects of pool %s",
                        differing.item(),
                        end - start,
                        name,
                    )
                    self.stats["verify_failed"] += 1
                    return False
                self.stats["verify_bytes"] += used
                start = end
            self.stats["verify_ok"] += 1
            if self.stats["verify_ok"] % 20 == 1:
                logger.info("Mooncake read verify: %s", self.stats)
        return True

    def cancel_queued_load(self, rid: str) -> bool:
        return self.pending_loads.pop(rid, None) is not None

    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        # An MLA dedup peer's layers complete at start; its data arrives through
        # the broadcast on the forward stream, ordered before any later reuse.
        return self.layer_done_counter.finish(counter_index)

    def freeze_gc_once(self) -> None:
        if self.gc_frozen:
            return
        # Transfer metadata creates many short-lived lists. Keep the mature
        # model graph out of cyclic GC scans before load or offload traffic.
        freeze_gc("Mooncake direct linker")
        self.gc_frozen = True

    def start_layer_wise_loading(self) -> int:
        broadcaster = self.mla_broadcaster
        if broadcaster is not None:
            # Compare the logical load order (not local slots), including empty
            # batches, before deciding collectively whether this batch can
            # broadcast.
            plan = [
                (rid, [(t.name, list(t.keys)) for t in transfers])
                for rid, transfers in self.pending_loads.items()
            ]
            digest = hashlib.sha256(repr(plan).encode()).digest()
            digests = [None] * torch.distributed.get_world_size(self.tp_group)
            torch.distributed.all_gather_object(digests, digest, group=self.tp_group)
            if any(other != digest for other in digests):
                logger.warning("MLA linker load plans differ; using all-rank reads.")
                broadcaster = None
        if not self.pending_loads:
            return -1
        self.freeze_gc_once()
        pending = self.pending_loads
        self.pending_loads = {}

        counter_index = self.layer_done_counter.update_producer()
        if broadcaster is not None:
            indices = {}
            for transfers in pending.values():
                for transfer in transfers:
                    indices.setdefault(transfer.name, []).append(transfer.host_indices)
            prepared = broadcaster.prepare_broadcast(
                {name: torch.cat(parts) for name, parts in indices.items()},
                device_module.current_stream(),
            )
            if not broadcaster.is_src:
                for layer in range(self.num_layers):
                    self.layer_done_counter.complete(counter_index, layer)
        ready = self.record_transfer_ready()
        if broadcaster is not None:
            self.broadcast_loads[counter_index] = (0, prepared, ready)
        if broadcaster is None or broadcaster.is_src:
            self.load_queue.put((counter_index, pending, ready))
        self.stats["load"] += len(pending)
        return counter_index

    def _broadcast_loaded_layers(self, index: int, threshold: int) -> None:
        batch = self.broadcast_loads.get(index)
        if batch is None:
            return
        first, prepared, ready = batch
        if first == 0:
            ready.wait(device_module.current_stream())
        # KV access may wait several times per layer, or skip sparse layers.
        # Launch each broadcast exactly once, in order, on the forward stream.
        for layer in range(first, threshold + 1):
            self.mla_broadcaster.broadcast_loaded_layer(layer, prepared)
        if threshold == self.num_layers - 1:
            del self.broadcast_loads[index]
        else:
            self.broadcast_loads[index] = (
                max(first, threshold + 1),
                prepared,
                ready,
            )

    def load_thread_func(self, queue: Queue | None = None) -> None:
        queue = self.load_queue if queue is None else queue
        while True:
            task = queue.get()
            try:
                if task is None:
                    return
                completion, pending, ready = task
                prefetch = isinstance(completion, Future)
                if prefetch and not completion.set_running_or_notify_cancel():
                    continue
                try:
                    if prefetch:
                        ready.synchronize()
                        completion.set_result(self.load_all_layers(pending))
                    else:
                        self.load_layer_wise(completion, list(pending.values()), ready)
                except BaseException as error:
                    if prefetch:
                        completion.set_result(False)
                    else:
                        self.layer_done_counter.fail(completion, error)
                    logger.exception(
                        "Mooncake %s load batch failed",
                        "prefetch" if prefetch else "layer-wise",
                    )
            finally:
                queue.task_done()

    def lookup_thread_func(self) -> None:
        while True:
            task = self.lookup_queue.get()
            try:
                if task is None:
                    return
                future, rid, transfers = task
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    future.set_result(self.lookup(rid, transfers))
                except BaseException as error:
                    future.set_exception(error)
            finally:
                self.lookup_queue.task_done()

    def load_layer_wise(
        self,
        counter_index: int,
        request_transfers: list[list[PoolTransfer]],
        ready_event=None,
    ) -> None:
        session_keys = []
        futures: list[list[Future]] = []
        try:
            batches: dict[PoolName, tuple[list[str], list[int]]] = {}
            for transfers in request_transfers:
                for transfer in transfers:
                    keys, _ = batches.setdefault(transfer.name, ([], []))
                    component_keys, _ = self.storage._get_hybrid_page_component_keys(
                        list(transfer.keys), transfer
                    )
                    keys.extend(self.storage._tag_keys(component_keys))
            # Wait before opening sessions so the slot fence does not consume
            # their leases. Key preparation above still overlaps the GPU work.
            if ready_event is not None:
                ready_event.synchronize()
            # Track every submitted key: a failed batch can still open some sessions.
            # Page-packed pools name the same object; open its session once.
            session_keys = list(
                dict.fromkeys(key for keys, _ in batches.values() for key in keys)
            )
            if session_keys:
                result = self.storage.store.batch_get_session_start(session_keys)
                if list(result) != [0] * len(session_keys):
                    raise RuntimeError(
                        f"Mooncake get session start failed: keys={len(session_keys)}, "
                        f"results={result}"
                    )
            for transfers in request_transfers:
                for transfer in transfers:
                    batches[transfer.name][1].extend(
                        self.pools[transfer.name].prepare_locations(
                            transfer.host_indices
                        )
                    )
            batches = {
                name: (keys, np.asarray(locations, dtype=np.int64))
                for name, (keys, locations) in batches.items()
            }

            groups = [
                range(start, min(start + self.load_layer_group, self.num_layers))
                for start in range(0, self.num_layers, self.load_layer_group)
            ]
            for group in groups:
                group_futures = []
                futures.append(group_futures)
                for name, (keys, locations) in batches.items():
                    meta = self._group_range_meta(name, locations, group)
                    if meta is None:
                        continue
                    if name in self.page_pack_part_pools():
                        meta = self._part_ranges(keys, *meta)
                    else:
                        meta = (keys, *meta)
                    group_futures.extend(self._submit_range_gets(name, *meta))
            for group, group_futures in zip(groups, futures):
                for future in group_futures:
                    future.result()
                for layer in group:
                    self.layer_done_counter.complete(counter_index, layer)
        except BaseException as error:
            # Failure wakes consumers, which may release the destination rows.
            # Stop every submitted write before publishing it.
            pending = [future for group_futures in futures for future in group_futures]
            for future in pending:
                future.cancel()
            wait(pending)
            self.layer_done_counter.fail(counter_index, error)
            logger.exception("Mooncake layer-wise load batch failed")
        finally:
            if session_keys:
                try:
                    self.storage.store.batch_get_session_end(session_keys)
                except BaseException as error:
                    self.layer_done_counter.fail(counter_index, error)
                    logger.exception("Mooncake layer-wise load session cleanup failed")

    def _group_range_meta(self, name: PoolName, locations: list[int], group: range):
        merged = None
        for layer in group:
            meta = self.pools[name].get_prepared_layer_range_meta(locations, layer)
            if meta is None:
                continue
            if merged is None:
                # Pool metadata may share read-only size/offset rows.
                # Grouping extends each row, so give it independent ownership.
                merged = tuple([list(row) for row in rows] for rows in meta)
                continue
            for merged_rows, rows in zip(merged, meta):
                for merged_row, row in zip(merged_rows, rows):
                    merged_row.extend(row)
        base = getattr(self, "page_pack_offsets", {}).get(name, 0)
        if merged is not None and base:
            # A packed pool's bytes start after the pools packed before it.
            ptrs, sizes, offsets = merged
            merged = (ptrs, sizes, [[base + o for o in row] for row in offsets])
        return merged

    def page_pack_part_pools(self):
        """The packed pools when their page is stored as two objects."""
        storage = self.storage
        if getattr(storage, "page_pack_head", 0):
            return storage.page_pack_pools
        return ()

    def _part_ranges(self, keys, ptrs, sizes, offsets):
        """Route each page's ranges to the object that holds them, cutting a
        range that crosses the boundary. ``keys`` holds two keys per page."""
        head = self.storage.page_pack_head
        result = ([], [], [], [])
        for page, row in enumerate(zip(ptrs, sizes, offsets)):
            parts = ([], [], []), ([], [], [])
            for ptr, size, offset in zip(*row):
                first = min(size, max(0, head - offset))
                if first:
                    for column, value in zip(parts[0], (ptr, first, offset)):
                        column.append(value)
                if size > first:
                    rest = (ptr + first, size - first, offset + first - head)
                    for column, value in zip(parts[1], rest):
                        column.append(value)
            for part, columns in enumerate(parts):
                if columns[0]:
                    result[0].append(keys[2 * page + part])
                    for out, column in zip(result[1:], columns):
                        out.append(column)
        return result

    def _submit_range_gets(
        self, name: PoolName, keys: list[str], ptrs, sizes, offsets
    ) -> Iterator[Future]:
        if not keys:
            return
        step = -(-len(keys) // self.load_threads)
        # Yield each future so the caller retains it even if a later submit fails.
        for start in range(0, len(keys), step):
            yield self.load_io_executor.submit(
                self._range_get,
                name,
                keys[start : start + step],
                ptrs[start : start + step],
                sizes[start : start + step],
                offsets[start : start + step],
            )

    def _get_layer_ranges(self, keys, ptrs, sizes, offsets):
        store = self.storage.store
        result = store.batch_get_into_multi_buffer_ranges(keys, ptrs, sizes, offsets)
        if result is None or isinstance(result, int):
            return result
        result = list(result)
        if len(result) != len(keys):
            return result
        expected = [sum(item) for item in sizes]
        # A long load can outlive its read leases: the first read of a lapsed key
        # reports -707, later reads -600. A renewal can race reads still in flight
        # on the old lease, so renew and retry a few times with backoff.
        for attempt in range(_LEASE_RENEW_ATTEMPTS):
            expired = [
                i
                for i, (value, want) in enumerate(zip(result, expected))
                if value != want
            ]
            if not expired or any(result[i] not in (-707, -600) for i in expired):
                return result
            if attempt:
                time.sleep(0.05 * 2 ** (attempt - 1))
            lapsed = list(dict.fromkeys(keys[i] for i in expired))
            renewed = list(store.batch_get_session_start(lapsed))
            if renewed != [0] * len(lapsed):
                raise RuntimeError(
                    f"Mooncake get session renewal failed: keys={len(lapsed)}, "
                    f"result_sample={renewed[:8]}"
                )
            retried = store.batch_get_into_multi_buffer_ranges(
                [keys[i] for i in expired],
                [ptrs[i] for i in expired],
                [sizes[i] for i in expired],
                [offsets[i] for i in expired],
            )
            if retried is None or isinstance(retried, int):
                return retried
            retried = list(retried)
            if len(retried) != len(expired):
                raise RuntimeError(
                    "Mooncake renewed range get returned wrong result count"
                )
            for index, value in zip(expired, retried):
                result[index] = value
        return result

    def _range_get(self, name: PoolName, keys, ptrs, sizes, offsets) -> None:
        result = self._get_layer_ranges(keys, ptrs, sizes, offsets)
        expected = [sum(item) for item in sizes]
        if result is None or isinstance(result, int) or list(result) != expected:
            raise RuntimeError(
                f"Mooncake range get failed for pool={name}: "
                f"transferred={result}, expected={expected}"
            )

    def offload(
        self, transfers: list[PoolTransfer], session_id: str | None = None
    ) -> bool:
        expanded = self.pool_group.resolve_transfers(transfers, allow_partial=True)
        if not expanded:
            return False
        self.freeze_gc_once()
        expanded = [
            t for t in self._tail_only(expanded) if t.name in self.offload_pools
        ]
        if not expanded:
            self.offload_results.put(True)
            return True
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        tokens = len(kv.keys) * self.page_size
        ready = self.record_transfer_ready()
        self.offload_queue.put((expanded, tokens, ready, session_id))
        return True

    def offload_thread_func(self) -> None:
        while True:
            task = self.offload_queue.get()
            try:
                if task is None:
                    return
                expanded, tokens, ready, session_id = task
                ready.synchronize()
                extra_info = (
                    HiCacheStorageExtraInfo(extra_info={"session_id": session_id})
                    if session_id
                    else None
                )
                results = self.storage.batch_set_v2(expanded, extra_info)
                success = all(all(pool_results) for pool_results in results.values())
                if success:
                    self.stats["offload"] += 1
                    if self.stats["offload"] == 1:
                        logger.info("Mooncake direct linker offload: tokens=%d", tokens)
                self.offload_results.put(success)
            except BaseException:
                logger.exception("Mooncake offload failed")
                self.offload_results.put(False)
            finally:
                self.offload_queue.task_done()

    def num_completed_offloads(self) -> int:
        return self.offload_results.qsize()

    def pop_completed_offload(self) -> bool:
        return self.offload_results.get_nowait()

    def reset(self) -> None:
        self.pending_loads.clear()
        # Both load modes must stop writing before any destination is recycled.
        if self.lookup_thread is not None:
            self.lookup_queue.join()
        self.load_queue.join()
        if self.read_workers:
            self.read_queue.join()
        self.offload_queue.join()
        self.broadcast_loads.clear()
        while True:
            try:
                self.offload_results.get_nowait()
            except Empty:
                break
        self.layer_done_counter.reset()

    def close(self) -> None:
        self.reset()
        if self.lookup_thread is not None:
            self.lookup_queue.put(None)
        self.load_queue.put(None)
        for _ in self.read_workers:
            self.read_queue.put(None)
        self.offload_queue.put(None)
        if self.lookup_thread is not None:
            self.lookup_thread.join()
        self.load_thread.join()
        for worker in self.read_workers:
            worker.join()
        self.offload_thread.join()
        self.load_io_executor.shutdown()
        logger.info("Mooncake direct linker stats: %s", self.stats)
        self.storage.close()
        if self.mla_broadcaster is not None:
            self.mla_broadcaster.destroy()
