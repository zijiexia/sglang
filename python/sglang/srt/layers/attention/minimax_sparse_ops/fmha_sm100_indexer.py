# SPDX-License-Identifier: Apache-2.0
"""The decode indexer of the external ``fmha_sm100`` package behind the MSA-v1
indexer plan (``SGLANG_MINIMAX_M3_FMHA_SM100_INDEXER=1``).

``fmha_sm100`` (MIT, MiniMax) is not part of this tree or of the serving image:
point ``SGLANG_MINIMAX_M3_FMHA_SM100_PATH`` at a directory that holds the
package (its ``fmha_sm100/`` folder with ``cute/`` and ``csrc/``). Its Q8KV4
paged decode indexer scores the same packed NVFP4 index pages this pool
stores, selects 15 ranked pages plus the forced local page, writes the ids as
``[row, head, 16]`` (the order the attention reads), and launches with a
programmatic dependency on the kernel that wrote the index queries, so it
overlaps that kernel's tail.

It is another kernel than the MSA-v1 indexer, so the selection is not
guaranteed to be the same in every row. ``..._INDEXER_COMPARE=1`` also runs the
MSA-v1 indexer on eager (non-captured) calls and logs how many rows select a
different page set and by how many ids.
"""

from __future__ import annotations

import fcntl
import logging
import os
import sys
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_PAGE = 128
_PAGE_BYTES = _PAGE * 72  # 64 bytes of codes and 8 block scales per token
_MAX_PAGES = 8192
_wrapper_cls = None
_unusable: Optional[str] = None
_logged: set = set()
_cmp = {"calls": 0, "rows": 0, "rows_differ": 0, "ids_differ": 0, "order_differ": 0}
_cmp_hist: dict = {}


def enabled() -> bool:
    return envs.SGLANG_MINIMAX_M3_FMHA_SM100_INDEXER.get()


def _log_once(message: str) -> None:
    if message not in _logged:
        _logged.add(message)
        logger.info("fmha_sm100 decode indexer %s", message)


def _load():
    """The package's Q8KV4 decode indexer wrapper class, or None (reason logged)."""
    global _wrapper_cls, _unusable
    if _wrapper_cls is not None or _unusable is not None:
        return _wrapper_cls
    path = envs.SGLANG_MINIMAX_M3_FMHA_SM100_PATH.get()
    if path and path not in sys.path:
        sys.path.append(path)
    try:
        from fmha_sm100.sparse import BatchDecodeIndexerQ8KV4Wrapper

        _wrapper_cls = BatchDecodeIndexerQ8KV4Wrapper
    except Exception as e:  # noqa: BLE001 - any import or build failure declines
        _unusable = f"not importable from {path or 'sys.path'}: {e!r}"
        _log_once(f"declined: {_unusable}")
    return _wrapper_cls


_built: set = set()


def _build_once(num_heads: int, device: torch.device) -> None:
    """Build (or load) the package's indexer and top-k for ``num_heads`` once
    per process, under a file lock: the package compiles into a per-node
    cache, and the ranks of a node start together."""
    if num_heads in _built or torch.cuda.is_current_stream_capturing():
        return
    lock_dir = os.path.join(os.path.expanduser("~"), ".cache", "sglang")
    os.makedirs(lock_dir, exist_ok=True)
    with open(os.path.join(lock_dir, "fmha_sm100_build.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            pages = torch.zeros((2, _PAGE, 72), dtype=torch.uint8, device=device)
            table = torch.arange(2, dtype=torch.int32, device=device).view(1, 2)
            lens = torch.full((1,), _PAGE + 2, dtype=torch.int32, device=device)
            for query_len in (8, 1):
                wrapper = _wrapper_cls(num_heads=num_heads)
                wrapper.plan(table, lens, query_len=query_len)
                q = torch.zeros(
                    (query_len, num_heads, 128),
                    dtype=torch.float8_e4m3fn,
                    device=device,
                )
                wrapper.run(q, pages)
            torch.cuda.synchronize(device)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    _built.add(num_heads)


def page_view(k_payload: torch.Tensor, k_scale: torch.Tensor) -> Optional[torch.Tensor]:
    """One layer's index pages as the package's ``[pages, 128, 72]`` uint8 view
    (a page's codes followed by its block scales), or None when the two pool
    views are not laid out that way."""
    pages = k_payload.shape[0]
    if not (
        k_payload.dtype == torch.uint8
        and tuple(k_payload.shape[1:]) == (_PAGE, 64)
        and k_payload.stride(1) == 64
        and k_payload.stride(2) == 1
        and k_scale.shape[0] == pages
        and k_scale.numel() == pages * _PAGE * 8
        and k_scale.stride(0) * k_scale.element_size() == k_payload.stride(0)
        and k_scale.data_ptr() - k_payload.data_ptr() == _PAGE * 64
        and k_payload.stride(0) >= _PAGE_BYTES
        and k_payload.stride(0) % 16 == 0
        and k_payload.data_ptr() % 16 == 0
    ):
        return None
    return torch.as_strided(k_payload, (pages, _PAGE, 72), (k_payload.stride(0), 72, 1))


class FmhaSm100DecodeIndexer:
    """One plan's indexer: bound to the plan's page table and KV lengths, which
    the plan rewrites in place before every step (then :meth:`update`)."""

    def __init__(
        self,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        num_heads: int,
        query_length: int,
        use_cuda_graph: bool,
    ):
        cls = _load()
        buffers = {}
        if use_cuda_graph:
            buffers = dict(block_table_buffer=page_table, seq_lens_buffer=seq_lens)
        self.wrapper = cls(
            num_heads=num_heads, use_cuda_graph=use_cuda_graph, **buffers
        )
        self.page_table = page_table
        self.seq_lens = seq_lens
        self.query_length = query_length

    def update(self) -> None:
        """After the page table and lengths changed; outside graph capture."""
        self.wrapper.plan(self.page_table, self.seq_lens, query_len=self.query_length)

    def run(self, q: torch.Tensor, pages: torch.Tensor, out: torch.Tensor) -> None:
        """``q`` [rows, heads, 128] E4M3, ``out`` [rows, heads, 16] int32."""
        self.wrapper.run(q, pages, out=out)


def build(
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_heads: int,
    query_length: int,
    max_pages: int,
    use_cuda_graph: bool,
) -> Optional[FmhaSm100DecodeIndexer]:
    """The indexer for a single-chunk plan, or None (flag off, package missing,
    or a shape it does not take)."""
    if not enabled() or _load() is None:
        return None
    why = None
    if num_heads not in (1, 2, 4):
        why = f"{num_heads} index heads"
    elif not 1 <= query_length <= 8:
        why = f"query length {query_length}"
    elif max_pages > _MAX_PAGES:
        why = f"{max_pages} pages per request"
    if why is None:
        try:
            indexer = FmhaSm100DecodeIndexer(
                page_table,
                seq_lens,
                num_heads=num_heads,
                query_length=query_length,
                use_cuda_graph=use_cuda_graph,
            )
        except Exception as e:  # noqa: BLE001 - a construction failure declines
            why = repr(e)
    if why is None:
        try:
            _build_once(num_heads, page_table.device)
        except Exception as e:  # noqa: BLE001 - a build failure declines
            why = f"kernel build failed: {e!r}"
    if why is not None:
        _log_once(f"declined: {why}")
        return None
    _log_once("selects the decode pages (SGLANG_MINIMAX_M3_FMHA_SM100_INDEXER)")
    return indexer


def compares() -> bool:
    return (
        envs.SGLANG_MINIMAX_M3_FMHA_SM100_INDEXER_COMPARE.get()
        and not torch.cuda.is_current_stream_capturing()
    )


def log_compare(got_rows: torch.Tensor, want_heads: torch.Tensor) -> None:
    """``got_rows`` [rows, heads, 16] from this indexer, ``want_heads``
    [heads, rows, 16] from the MSA-v1 indexer: count (row, head) lists whose
    page sets differ, the ids involved, and lists with the same set in another
    order."""
    want = want_heads.permute(1, 0, 2)
    present = (got_rows.unsqueeze(-1) == want.unsqueeze(-2)).any(-1)
    missing = (~present).sum(-1)  # ids of this list the other does not have
    differ = missing > 0
    order = (~differ) & (got_rows != want).any(-1)
    _cmp["calls"] += 1
    _cmp["rows"] += differ.numel()
    _cmp["rows_differ"] += int(differ.sum().item())
    _cmp["ids_differ"] += int(missing.sum().item())
    _cmp["order_differ"] += int(order.sum().item())
    for n in missing[differ].tolist():
        _cmp_hist[n] = _cmp_hist.get(n, 0) + 1
    if _cmp["calls"] <= 20 or _cmp["calls"] % 500 == 0:
        logger.info(
            "fmha_sm100_indexer compare calls=%d lists=%d set_differs=%d (%.4f%%) "
            "ids_differing=%d same_set_other_order=%d histogram=%s (this call: rows=%d differ=%d)",
            _cmp["calls"],
            _cmp["rows"],
            _cmp["rows_differ"],
            100.0 * _cmp["rows_differ"] / max(_cmp["rows"], 1),
            _cmp["ids_differ"],
            _cmp["order_differ"],
            dict(sorted(_cmp_hist.items())),
            got_rows.shape[0],
            int(differ.sum().item()),
        )
