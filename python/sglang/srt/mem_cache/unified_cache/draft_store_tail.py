"""Draft KV in the external store: only the last window of each prompt.

An all-sliding-window draft reads the last ``window`` positions and nothing
else. For a prompt of ``L`` tokens the draft KV of a page is needed only from
page ``max(0, L - window) // page`` on, so the store keeps a page's draft
object only when some prompt had the page in its tail:

- write: a request's inserted pages get a draft object from its tail on;
- hit:   a store hit needs the draft objects of the tail pages below the hit
         only, and is cut back to the first one that is missing;
- read:  draft objects are read for the tail pages only.

A page read without its draft object sits in the device cache with draft rows
that hold no data. ``missing`` remembers those KV pages until a request inserts
a page it computed into the same slots, and a request whose tail covers one has
its device prefix capped there.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Iterable, Optional


class DraftStoreTail:
    def __init__(self, window_tokens: int, page_size: int, pages=None):
        if window_tokens <= 0:
            raise ValueError("draft_tail_tokens must be positive.")
        self.window = int(window_tokens)
        self.page = int(page_size)
        # KV page rows (slot // page) whose draft rows were not read.
        self.missing: set[int] = set()
        # SGLANG_DSPARK_PREFILL_DRAFT_KV_TAIL_POOL: the draft pool holds only
        # the pages its page table (PrefillDraftTailPages) maps, so a page has
        # draft rows exactly when it is mapped, computed pages included.
        self.pages = pages
        self.stats: Counter = Counter()

    def first_page(self, prompt_len: int) -> int:
        """First page whose draft KV a prompt of ``prompt_len`` tokens needs."""
        return max(0, int(prompt_len) - self.window) // self.page

    def tail_from(self, prompt_len: Optional[int], first_token: int, pages: int) -> int:
        """Index, in a span of ``pages`` pages starting at ``first_token``, of
        the first page that needs draft KV. Without a prompt length every page
        does."""
        if prompt_len is None:
            return 0
        return min(
            pages, max(0, self.first_page(prompt_len) - first_token // self.page)
        )

    def has_missing(self) -> bool:
        """Whether any device page may be without draft rows."""
        return self.pages is not None or bool(self.missing)

    def is_missing(self, kv_page: int) -> bool:
        if self.pages is not None:
            return not self.pages.mapped(kv_page)
        return kv_page in self.missing

    def num_missing(self) -> int:
        return len(self.missing)

    def mark_loaded(self, kv_pages: Iterable[int], tail_from: int, owner=None) -> bool:
        """A read is about to fill ``kv_pages``, with draft rows from
        ``tail_from`` on. False when the tail pool has no pages for it; the
        read must then not be issued."""
        kv_pages = list(kv_pages)
        with_draft = len(kv_pages) - min(tail_from, len(kv_pages))
        if self.pages is not None:
            placed = self.pages.place(owner, kv_pages, tail_from, admitted=False)
            if placed < with_draft:
                self.pages.release(owner)
                return False
        else:
            self.missing.update(kv_pages[:tail_from])
            self.missing.difference_update(kv_pages[tail_from:])
        self.stats["loaded_pages"] += len(kv_pages)
        self.stats["loaded_draft_pages"] += with_draft
        return True

    def mark_computed(self, kv_pages: Iterable[int]) -> None:
        # With the tail pool the prefill forward placed its own pages.
        if self.pages is None:
            self.missing.difference_update(kv_pages)

    def first_missing(self, kv_pages: Iterable[int]) -> Optional[int]:
        """Index of the first page of ``kv_pages`` without draft rows."""
        if self.pages is not None:
            return self.pages.first_unmapped(kv_pages)
        if not self.missing:
            return None
        for index, kv_page in enumerate(kv_pages):
            if kv_page in self.missing:
                return index
        return None


def draft_sliding_window(model_path: Optional[str]) -> Optional[int]:
    """The draft model's sliding window in tokens, when its config says so."""
    if not model_path:
        return None
    try:
        with open(os.path.join(model_path, "config.json")) as f:
            config = json.load(f)
    except (OSError, ValueError):
        return None
    for scope in (config.get("text_config") or {}, config):
        window = scope.get("sliding_window")
        if isinstance(window, int) and window > 0:
            return window
    return None
