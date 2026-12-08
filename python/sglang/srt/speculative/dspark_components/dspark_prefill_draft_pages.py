"""A small draft KV pool for a PD prefill server running DSpark with an
all-sliding-window MHA draft (``SGLANG_DSPARK_PREFILL_DRAFT_KV_TAIL_POOL=1``,
with ``SGLANG_DSPARK_DRAFT_KV_TAIL_RING=1`` and the linker's
``draft_tail_tokens``).

The prefill server never runs the draft. It holds draft KV only to hand it on:
the last window of a request to decode, the last window of a stored prompt to
the store, and the last window of a cached prefix to the next request that
hits it. So instead of one draft row per target KV slot, the draft pool has a
fixed number of pages, and a target KV page gets one only while it lies in the
last window of some request:

    first_page(L) = max(0, L - window) // page       (the request's tail start)
    computed or loaded page >= first_page  ->  mapped to a draft page, pinned
    computed or loaded page <  first_page  ->  not mapped

``page_of`` maps a target KV page to its draft page (0: none, the sink page).
A page a request relies on is pinned until the request leaves (its transfer to
decode is over) and, for a store write, until the write is acknowledged.
Unpinned mappings are kept, oldest use first out, so a later request that hits
a cached prefix finds the draft KV of its own last window there. When it does
not, its device prefix is capped at the first page without draft KV and the
target computes from there (at most one window), exactly as for a page that
was read from the store without draft KV (``draft_store_tail.py``).

Capacity: a request pins at most ``pages_per_req`` pages, so ``pages_per_req
* request rows`` pages always serve the requests in a batch. What is above
that (``pending_budget``) serves owners that hold no request row yet: loads
that have not been adopted and store writes that outlive their request. A load
that does not fit is refused and issued again later.
"""

from __future__ import annotations

import logging
from collections import Counter, OrderedDict
from typing import Hashable, Iterable, Optional, Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Request rows' worth of pages kept, above the admitted requests' own, for
# loads not adopted yet and for store writes in flight.
DEFAULT_PENDING_REQUESTS = 32


def prefill_draft_tail_pool_enabled(disaggregation_mode: Optional[str]) -> bool:
    from sglang.srt.environ import envs

    return (
        disaggregation_mode == "prefill"
        and envs.SGLANG_DSPARK_PREFILL_DRAFT_KV_TAIL_POOL.get()
    )


def tail_pages_per_request(window: int, page_size: int) -> int:
    """Pages from ``max(0, L - window)`` rounded down to a page up to ``L``."""
    return -(-(window + page_size - 1) // page_size)


def prefill_draft_tail_pool_pages(
    *, window: int, page_size: int, request_rows: int, configured: int = 0
) -> int:
    """Usable pages of the pool (the sink page is extra). ``configured`` > 0
    is the page count; < 0 sizes it for that many requests' loads above the
    request rows' own pages (a small pool, to exercise page reuse)."""
    per_req = tail_pages_per_request(window, page_size)
    if configured < 0:
        return per_req * (request_rows - configured)
    floor = per_req * (request_rows + 1)
    if configured > 0:
        if configured < floor:
            raise ValueError(
                "SGLANG_DSPARK_PREFILL_DRAFT_KV_TAIL_POOL_PAGES="
                f"{configured} is below {floor} = {per_req} pages for each of "
                f"{request_rows} request rows and one load."
            )
        return configured
    return per_req * (request_rows + DEFAULT_PENDING_REQUESTS)


def prefill_draft_tail_pool_rows(
    draft_hf_config, *, request_rows: int, page_size: int
) -> int:
    """Draft pool rows (the pool adds its padding page, which is the sink);
    the target's budget charge and the draft's allocation both size the pool
    here."""
    from sglang.srt.environ import envs
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_attention_sliding_window_size,
    )

    window = get_dflash_attention_sliding_window_size(draft_hf_config) + 1
    pages = prefill_draft_tail_pool_pages(
        window=window,
        page_size=page_size,
        request_rows=request_rows,
        configured=envs.SGLANG_DSPARK_PREFILL_DRAFT_KV_TAIL_POOL_PAGES.get(),
    )
    return pages * page_size


class PrefillDraftTailPages:
    """Which target KV pages have draft KV, and where."""

    def __init__(
        self,
        *,
        draft_pages: int,
        target_pages: int,
        page_size: int,
        window: int,
        request_rows: int,
        device: Optional[torch.device] = None,
    ):
        self.page = int(page_size)
        self.window = int(window)
        self.capacity = int(draft_pages)
        self.pages_per_req = tail_pages_per_request(self.window, self.page)
        self.pending_budget = self.capacity - self.pages_per_req * int(request_rows)
        if self.pending_budget < self.pages_per_req:
            raise ValueError(
                f"A prefill draft tail pool of {self.capacity} pages leaves "
                f"{self.pending_budget} for loads; one load needs "
                f"{self.pages_per_req}."
            )
        # Draft page 0 is the sink: rows of pages without a draft page land there.
        self._free = list(range(self.capacity, 0, -1))
        # target page -> draft page, least recently used first.
        self._lru: OrderedDict[int, int] = OrderedDict()
        self._pins: dict[int, int] = {}
        self._owners: dict[Hashable, set[int]] = {}
        self._admitted: set[Hashable] = set()
        # Pins held by owners without a request row (counted per owner).
        self._pending_pins = 0
        self._map = np.zeros(int(target_pages), dtype=np.int64)
        self.page_of = torch.zeros(int(target_pages), dtype=torch.int64, device=device)
        self._dirty: dict[int, int] = {}
        self.stats: Counter = Counter()

    # ---- queries ----

    def first_page(self, prompt_len: int) -> int:
        return max(0, int(prompt_len) - self.window) // self.page

    def mapped(self, target_page: int) -> bool:
        return target_page in self._lru

    def first_unmapped(self, target_pages: Iterable[int]) -> Optional[int]:
        for index, target_page in enumerate(target_pages):
            if target_page not in self._lru:
                return index
        return None

    def is_admitted(self, owner: Hashable) -> bool:
        return owner in self._admitted

    def held(self, owner: Hashable) -> list[int]:
        """Target pages ``owner`` has pinned."""
        return sorted(self._owners.get(owner, ()))

    def draft_pages(self, target_pages: np.ndarray) -> np.ndarray:
        """Draft page of each target page, 0 where it has none."""
        target_pages = np.asarray(target_pages, dtype=np.int64)
        known = target_pages < len(self._map)
        return np.where(known, self._map[np.where(known, target_pages, 0)], 0)

    def map_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """Target KV slots -> draft pool rows, on the CPU (the linker's page
        lists). Slots of pages without a draft page land on the sink page."""
        slots = indices.detach().to(device="cpu", dtype=torch.int64)
        flat = slots.flatten().numpy()
        rows = self.draft_pages(flat // self.page) * self.page + flat % self.page
        return torch.from_numpy(rows).reshape(slots.shape)

    def rows(self, cache_loc: torch.Tensor) -> torch.Tensor:
        """Target KV slots -> draft pool rows, on the device."""
        if self._dirty:
            keys = torch.tensor(list(self._dirty), dtype=torch.int64)
            values = torch.tensor(list(self._dirty.values()), dtype=torch.int64)
            self.page_of.index_copy_(
                0, keys.to(self.page_of.device), values.to(self.page_of.device)
            )
            self._dirty.clear()
        loc = cache_loc.to(device=self.page_of.device, dtype=torch.int64)
        # A slot past the table has no draft page (never one that was placed).
        pages = loc // self.page
        last = self.page_of.shape[0] - 1
        draft = torch.where(pages <= last, self.page_of[pages.clamp(max=last)], 0)
        return draft * self.page + loc % self.page

    def state(self) -> dict[str, int]:
        return {
            "pages": self.capacity,
            "mapped": len(self._lru),
            "pinned": len(self._pins),
            "owners": len(self._owners),
            "pending_pins": self._pending_pins,
            **dict(sorted(self.stats.items())),
        }

    # ---- changes ----

    def _set(self, target_page: int, draft_page: int) -> None:
        if target_page >= len(self._map):
            # The target pool has more pages than it reported: grow the table.
            grow = target_page + 1 - len(self._map)
            self._map = np.concatenate([self._map, np.zeros(grow, dtype=np.int64)])
            self.page_of = torch.cat([self.page_of, self.page_of.new_zeros(grow)])
        self._map[target_page] = draft_page
        self._dirty[target_page] = draft_page

    def _unmap(self, target_page: int) -> None:
        draft_page = self._lru.pop(target_page, None)
        if draft_page is None:
            return
        if self._pins.pop(target_page, 0):
            # A page is recomputed or reloaded only by the request that owns
            # its slot, after every reader of the old content has gone.
            self.stats["unmapped_pinned_pages"] += 1
            for pages in self._owners.values():
                pages.discard(target_page)
        self._free.append(draft_page)
        self._set(target_page, 0)

    def _take_page(self) -> Optional[int]:
        if self._free:
            return self._free.pop()
        for target_page, draft_page in self._lru.items():
            if target_page not in self._pins:
                del self._lru[target_page]
                self._set(target_page, 0)
                self.stats["reused_pages"] += 1
                return draft_page
        return None

    def _pin(self, owner: Hashable, target_page: int) -> None:
        pages = self._owners.setdefault(owner, set())
        if target_page in pages:
            return
        pages.add(target_page)
        self._pins[target_page] = self._pins.get(target_page, 0) + 1
        if owner not in self._admitted:
            self._pending_pins += 1

    def _unpin(self, target_page: int) -> None:
        count = self._pins.get(target_page, 0) - 1
        if count > 0:
            self._pins[target_page] = count
        else:
            self._pins.pop(target_page, None)

    def _room(self, owner: Hashable, target_pages: Sequence[int], forced: bool) -> int:
        """How many of ``target_pages`` ``owner`` may pin."""
        if forced or owner in self._admitted:
            return len(target_pages)
        held = self._owners.get(owner, ())
        new = [p for p in target_pages if p not in held]
        left = self.pending_budget - self._pending_pins
        if len(new) <= left:
            return len(target_pages)
        # Stop before the page that does not fit.
        allowed = 0
        for index, target_page in enumerate(target_pages):
            if target_page not in held:
                if allowed >= left:
                    return index
                allowed += 1
        return len(target_pages)

    def admit(self, owner: Hashable) -> None:
        """``owner`` holds a request row from here on."""
        if owner in self._admitted:
            return
        self._admitted.add(owner)
        self._pending_pins -= len(self._owners.get(owner, ()))

    def place(
        self,
        owner: Hashable,
        target_pages: Sequence[int],
        tail_from: int,
        *,
        admitted: bool,
    ) -> int:
        """``owner`` is about to fill ``target_pages`` (computed or read from
        the store): the pages from ``tail_from`` on get a draft page and are
        pinned, the ones below lose theirs. Returns how many pages from
        ``tail_from`` on were placed; fewer than asked only when the pool has
        no page left for this owner."""
        if admitted:
            self.admit(owner)
        for target_page in target_pages[:tail_from]:
            self._unmap(target_page)
        tail = list(target_pages[tail_from:])
        room = self._room(owner, tail, forced=False)
        placed = 0
        for target_page in tail[:room]:
            if target_page in self._lru:
                self._lru.move_to_end(target_page)
            else:
                draft_page = self._take_page()
                if draft_page is None:
                    break
                self._lru[target_page] = draft_page
                self._set(target_page, draft_page)
            self._pin(owner, target_page)
            placed += 1
        self.stats["placed_pages"] += placed
        if placed < len(tail):
            self.stats[
                "admitted_unplaced_pages" if admitted else "pending_unplaced_pages"
            ] += len(tail) - placed
        return placed

    def pin(
        self,
        owner: Hashable,
        target_pages: Sequence[int],
        *,
        admitted: bool = False,
        forced: bool = False,
    ) -> bool:
        """Pin pages that already have draft KV (a cached prefix's last
        window, or the pages of a store write). False, and nothing pinned,
        when one has none or the owner has no room."""
        target_pages = list(target_pages)
        if any(target_page not in self._lru for target_page in target_pages):
            return False
        if admitted:
            self.admit(owner)
        if self._room(owner, target_pages, forced) < len(target_pages):
            return False
        for target_page in target_pages:
            self._lru.move_to_end(target_page)
            self._pin(owner, target_page)
        return True

    def release(self, owner: Hashable) -> None:
        pages = self._owners.pop(owner, None)
        if owner in self._admitted:
            self._admitted.discard(owner)
        elif pages:
            self._pending_pins -= len(pages)
        for target_page in pages or ():
            self._unpin(target_page)

    def rebind(self, owner: Hashable, old_page: int, new_page: int) -> None:
        """The tree kept ``new_page`` for content ``owner`` also computed into
        ``old_page``, and frees ``old_page``. The draft KV follows the content:
        ``new_page`` takes ``old_page``'s draft page unless it has its own."""
        draft_page = self._lru.get(old_page)
        if draft_page is None or old_page == new_page:
            return
        pages = self._owners.get(owner, set())
        held = old_page in pages
        if held:
            pages.discard(old_page)
            self._unpin(old_page)
            if owner not in self._admitted:
                self._pending_pins -= 1
        if new_page in self._lru:
            self._unmap(old_page)
        else:
            if old_page in self._pins:
                # Someone else still reads the old page's draft rows.
                self.stats["rebind_kept_pinned_pages"] += 1
                return
            del self._lru[old_page]
            self._set(old_page, 0)
            self._lru[new_page] = draft_page
            self._set(new_page, draft_page)
            self.stats["rebound_pages"] += 1
        if held:
            self._lru.move_to_end(new_page)
            self._pin(owner, new_page)
