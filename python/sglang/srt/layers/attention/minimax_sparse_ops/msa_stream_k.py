# SPDX-License-Identifier: Apache-2.0
"""Balanced tail schedule for the MSA-v1 Q8KV4 decode attention.

The Q8KV4 decode kernel runs one work item per (query row, KV head): 16 KV
tiles (TopK pages) each. With ``C`` CTAs (one per SM) and ``N`` items the
package's planner fills ``N // C`` whole waves and then handles the remaining
``T = N % C`` tail items one of two ways:

* ``T <= C / 2``: persistent stream-K. Every tail item is cut into the same
  number of equal KV ranges, one range per CTA, merged inside the kernel.
* ``T > C / 2``: nothing to cut that way, so it drops the persistent schedule
  altogether and launches the direct grid, one CTA per item. The last wave then
  costs a whole item although only ``T / C`` of the SMs have work, and the row
  counts that land there (129-152, 172-190, ... rows on a 152-SM GPU) pay up to
  one wave more than their share.

This module builds the schedule for the second case on the same kernel: the
tail items' tiles are laid end to end and cut into ``C`` equal contiguous
chunks, one per CTA. A chunk may cross an item boundary, so a CTA runs at most
two partial items after its whole ones and an item is cut into at most three
segments. The kernel's work list and its in-kernel merge already take segments
of any length and count (the merge folds an item's slots in KV order whichever
CTA arrives last), so only the host-side work list differs.

The schedule is installed on the package's plan object after ``plan()`` by a
small extension compiled against the package's own plan header (the package
keeps the plan opaque to Python). ``SGLANG_MINIMAX_M3_MSA_STREAM_K_TAIL``
selects it; any failure keeps the package's plan.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

TILES_PER_ITEM = 16  # TopK pages of 128 tokens, one kernel tile each
MAX_SEGMENTS = 8  # slots the kernel stages for one item's merge
# A merge slot: 16 heads x 128 BF16 of partial output, then 16 FP32 LSEs.
SLOT_BYTES = 16 * 128 * 2 + 16 * 4
# Chunk ends closer than this to an item boundary move onto it: a segment this
# short costs a query load and a pipeline restart for almost no KV work.
MIN_SEGMENT_TILES = 2

MODES = ("off", "whole", "cut", "cut-all")


@dataclass(frozen=True)
class Schedule:
    """Work list of the persistent kernel, in the package's plan format."""

    work_range: List[int]  # per CTA: (end << 32) | begin into the work arrays
    work_info: List[int]  # per work: (query << 32) | (head << 16) | request
    kv_begin: List[int]  # per work, kernel tiles
    kv_end: List[int]
    split_idx: List[int]  # per work: its segment's slot, in KV order
    split_count: List[int]  # per work: segments of its item (1 = stored directly)
    max_segments: int
    first_tail_item: int
    tail_items: int

    @property
    def num_ctas(self) -> int:
        return len(self.work_range)


def package_tail_mode(num_items: int, num_ctas: int) -> str:
    """What the package's planner does with ``num_items`` on ``num_ctas`` CTAs:
    ``"direct"`` (one CTA per item, no persistent schedule) or ``"uniform"``
    (persistent, every tail item in the same number of equal segments)."""
    tail = num_items % num_ctas
    if tail == 0 or num_ctas // tail < 2:
        return "direct"
    return "uniform"


def _chunk_bounds(tail_items: int, num_ctas: int, min_segment: int) -> List[int]:
    """Ends of the CTAs' chunks along the tail items' tiles laid end to end."""
    total = tail_items * TILES_PER_ITEM
    bounds = [(cta * total) // num_ctas for cta in range(num_ctas + 1)]
    for cta in range(1, num_ctas):
        offset = bounds[cta] % TILES_PER_ITEM
        if 0 < offset < min_segment:
            bounds[cta] -= offset
        elif offset > TILES_PER_ITEM - min_segment:
            bounds[cta] += TILES_PER_ITEM - offset
    # Snapping moves a bound by less than a chunk only while chunks are longer
    # than the snap distance; keep the sequence monotonic for the short ones.
    for cta in range(1, num_ctas + 1):
        bounds[cta] = max(bounds[cta], bounds[cta - 1])
    return bounds


def _pack(
    per_cta: List[List[tuple]],
    segments: List[int],
    first_tail_item: int,
    query_length: int,
    num_kv_heads: int,
) -> Schedule:
    """Flatten per-CTA (item, tile begin, tile end, segment) works."""
    items_per_request = query_length * num_kv_heads
    work_range: List[int] = []
    work_info: List[int] = []
    kv_begin: List[int] = []
    kv_end: List[int] = []
    split_idx: List[int] = []
    split_count: List[int] = []
    for works in per_cta:
        begin = len(work_info)
        for item, tile_begin, tile_end, segment in works:
            request, rest = divmod(item, items_per_request)
            query, head = divmod(rest, num_kv_heads)
            work_info.append((query << 32) | (head << 16) | request)
            kv_begin.append(tile_begin)
            kv_end.append(tile_end)
            split_idx.append(segment)
            split_count.append(
                segments[item - first_tail_item] if item >= first_tail_item else 1
            )
        work_range.append((len(work_info) << 32) | begin)
    return Schedule(
        work_range=work_range,
        work_info=work_info,
        kv_begin=kv_begin,
        kv_end=kv_end,
        split_idx=split_idx,
        split_count=split_count,
        max_segments=max(segments, default=1),
        first_tail_item=first_tail_item,
        tail_items=len(segments),
    )


def build_whole_schedule(
    batch_size: int, query_length: int, num_kv_heads: int, num_ctas: int
) -> Schedule:
    """Every item whole, dealt round-robin to the CTAs: the direct grid's work
    on the persistent kernel. No item is cut, so nothing is merged and the
    output is the direct grid's, byte for byte."""
    if min(batch_size, query_length, num_kv_heads, num_ctas) <= 0:
        raise ValueError("schedule dimensions must be positive")
    num_items = batch_size * query_length * num_kv_heads
    per_cta = [
        [(item, 0, TILES_PER_ITEM, 0) for item in range(cta, num_items, num_ctas)]
        for cta in range(num_ctas)
    ]
    return _pack(per_cta, [], num_items, query_length, num_kv_heads)


def build_contiguous_schedule(
    batch_size: int,
    query_length: int,
    num_kv_heads: int,
    num_ctas: int,
    *,
    min_segment: int = MIN_SEGMENT_TILES,
) -> Optional[Schedule]:
    """The balanced schedule of a decode batch, or None when there is no tail
    to balance or an item would need more segments than the merge stages."""
    num_items = batch_size * query_length * num_kv_heads
    if min(batch_size, query_length, num_kv_heads, num_ctas) <= 0:
        raise ValueError("schedule dimensions must be positive")
    waves, tail_items = divmod(num_items, num_ctas)
    if tail_items == 0:
        return None
    first_tail_item = waves * num_ctas

    # Whole waves first, as the package orders them: a CTA's partial items and
    # their merges come last.
    per_cta: List[List[tuple]] = [
        [(item, 0, TILES_PER_ITEM, 0) for item in range(cta, first_tail_item, num_ctas)]
        for cta in range(num_ctas)
    ]
    bounds = _chunk_bounds(tail_items, num_ctas, min_segment)
    segments = [0] * tail_items
    for cta in range(num_ctas):
        begin, end = bounds[cta], bounds[cta + 1]
        while begin < end:
            local = begin // TILES_PER_ITEM
            item_end = min(end, (local + 1) * TILES_PER_ITEM)
            per_cta[cta].append(
                (
                    first_tail_item + local,
                    begin - local * TILES_PER_ITEM,
                    item_end - local * TILES_PER_ITEM,
                    segments[local],
                )
            )
            segments[local] += 1
            begin = item_end
    if max(segments) > MAX_SEGMENTS:
        return None
    return _pack(per_cta, segments, first_tail_item, query_length, num_kv_heads)


def select_schedule(
    mode: str,
    batch_size: int,
    query_length: int,
    num_kv_heads: int,
    num_ctas: int,
) -> Optional[Schedule]:
    """The schedule to install for ``mode``, or None to keep the package's.

    ``whole`` and ``cut`` replace only the plans the package launches as a
    direct grid: ``whole`` with the same whole items on the persistent kernel,
    ``cut`` with the balanced tail. ``cut-all`` also replaces the package's
    uniform stream-K plans (for measurements)."""
    if mode not in MODES:
        raise ValueError(
            f"SGLANG_MINIMAX_M3_MSA_STREAM_K_TAIL must be one of {MODES}, got {mode!r}"
        )
    if mode == "off":
        return None
    num_items = batch_size * query_length * num_kv_heads
    direct = package_tail_mode(num_items, num_ctas) == "direct"
    if mode != "cut-all" and not direct:
        return None
    if mode == "whole":
        return build_whole_schedule(batch_size, query_length, num_kv_heads, num_ctas)
    schedule = build_contiguous_schedule(
        batch_size, query_length, num_kv_heads, num_ctas
    )
    if schedule is None or schedule.max_segments < 2:
        return None
    return schedule


@cache
def _plan_extension():
    """The extension that reads and replaces the schedule of a package plan."""
    import tvm_ffi
    from inference.msa_v1.attention.decode import q8kv4
    from torch.utils.cpp_extension import load

    return load(
        name="sglang_minimax_msa_stream_k_plan",
        sources=[str(Path(__file__).with_name("msa_stream_k_plan.cpp"))],
        extra_include_paths=[
            str(Path(q8kv4.__file__).parent / "csrc" / "api"),
            str(Path(tvm_ffi.__file__).parent / "include"),
        ],
        extra_cflags=["-std=c++20", "-O2"],
    )


def plan_schedule(backend_plan) -> dict:
    """The schedule a package plan currently holds (host copies), for tests."""
    return _plan_extension().schedule(backend_plan)


def install(backend_plan, schedule: Schedule, *, device, gqa_group_size: int) -> None:
    """Replace the schedule of a package plan with ``schedule``."""
    import torch

    def gpu(values, dtype):
        return torch.tensor(values, dtype=dtype, device=device)

    # The package's planner may still be writing the buffers this replaces.
    torch.cuda.synchronize(device)
    slot_elements = gqa_group_size * (128 * 2 + 4) // 2
    if slot_elements * 2 != SLOT_BYTES:
        raise ValueError("the in-kernel merge is built for 16 query heads per KV head")
    # The kernel reads its work list only on the split path (more than one
    # split and a merge workspace); a schedule of whole items claims two slots
    # it never writes.
    slots = max(schedule.max_segments, 2)
    merge_items = max(schedule.tail_items, 1)
    _plan_extension().install(
        backend_plan,
        gpu(schedule.work_range, torch.int64),
        gpu(schedule.work_info, torch.int64),
        gpu(schedule.kv_begin, torch.int32),
        gpu(schedule.kv_end, torch.int32),
        gpu(schedule.split_idx, torch.int32),
        gpu(schedule.split_count, torch.int32),
        torch.zeros(merge_items, dtype=torch.int32, device=device),
        torch.empty(
            merge_items * slots * slot_elements, dtype=torch.bfloat16, device=device
        ),
        slots,
        schedule.first_tail_item,
    )


def maybe_install(
    wrapper,
    *,
    mode: str,
    batch_size: int,
    query_length: int,
    num_kv_heads: int,
    gqa_group_size: int,
    device,
) -> bool:
    """Install the balanced schedule on a planned package wrapper when ``mode``
    selects one for the batch. Returns whether the plan was replaced."""
    import torch

    if mode == "off" or gqa_group_size != 16:
        return False
    num_ctas = torch.cuda.get_device_properties(device).multi_processor_count
    schedule = select_schedule(mode, batch_size, query_length, num_kv_heads, num_ctas)
    if schedule is None:
        return False
    backend_plan = wrapper._plan_state.backend_plan
    install(backend_plan, schedule, device=device, gqa_group_size=gqa_group_size)
    return True
