"""Placement-only EPLB for MegaMoE decode (``SGLANG_EPLB_FITTED_PLACEMENT``).

Keeps the expert placement fitted to the running traffic without putting
anything on the per-layer MoE launch path:

- No redundant experts. The logical -> physical map of a layer is a
  permutation, applied inside the fused route-and-stage kernel
  (``SGLANG_OPT_MEGAMOE_FUSED_ROUTING``), which also counts the routed pairs per
  logical expert while a device flag is set. No extra kernel, no host round trip.
- The flag is set only for the last ``window`` forward passes of each
  ``interval``, and only on passes that decode. One host write per window edge,
  nothing per step.
- At the window end the counts are all-reduced once. Each layer is refitted
  starting from its current placement (experts swap between ranks only while
  that lowers the busiest rank), a few layers per forward pass. Nothing moves
  unless the whole rearrangement lowers the summed busiest-rank load of the
  window by ``SGLANG_EPLB_FITTED_MIN_TOTAL_GAIN``: traffic drifts, and chasing
  the last few percent costs more transfers than it saves.
- Weights then move one layer per forward pass, between two passes: transfer,
  local copy of the received slots, the layer's map rows. Every rank does the
  same work at the same pass, keyed by the pass counter.
  ``SGLANG_EPLB_FITTED_ASYNC_MOVE`` instead lets a layer's transfer run beside
  the next pass. It is off by default and not safe: a transfer in flight shares
  the GPU with the MegaMoE kernel, whose grid and NVLink barriers assert on a
  timeout when one rank falls behind (seen on hardware).

Every decision is taken from all-reduced data, so all ranks agree.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import P2POp

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_GLOBAL: Optional[FittedPlacementManager] = None


def get_fitted_placement() -> Optional[FittedPlacementManager]:
    return _GLOBAL


def set_fitted_placement(value: Optional[FittedPlacementManager]) -> None:
    global _GLOBAL
    _GLOBAL = value


def fitted_placement_requested() -> bool:
    return envs.SGLANG_EPLB_FITTED_PLACEMENT.get()


# ----------------------------------- the fit -----------------------------------


def rank_loads(load: np.ndarray, physical_to_logical: np.ndarray, ep_size: int):
    """Routed pairs received by each rank: ``[ep_size]`` int64."""
    return load[physical_to_logical].reshape(ep_size, -1).sum(axis=1)


def balancedness(
    loads: np.ndarray, physical_to_logical: np.ndarray, ep_size: int
) -> float:
    """sum over layers of the mean rank load / sum over layers of the busiest
    rank's load. 1.0 is perfectly even; layers without traffic do not count."""
    mean_sum = max_sum = 0.0
    for layer_load, layer_map in zip(loads, physical_to_logical, strict=True):
        per_rank = rank_loads(layer_load, layer_map, ep_size)
        mean_sum += float(per_rank.mean())
        max_sum += float(per_rank.max())
    return mean_sum / max_sum if max_sum > 0 else 1.0


def _improve_by_swaps(
    load: np.ndarray, groups: np.ndarray, max_swaps: int
) -> Tuple[np.ndarray, int]:
    """Swap one expert of the busiest rank with one of another rank while that
    lowers the larger of the two loads below the current maximum. ``groups`` is
    ``[ep_size, per_rank]`` logical ids; returns the new groups and the swaps."""
    groups = groups.copy()
    sums = load[groups].sum(axis=1)
    ep_size, per_rank = groups.shape
    swaps = 0
    while swaps < max_swaps:
        busiest = int(sums.argmax())
        top = int(sums[busiest])
        mine = load[groups[busiest]]  # [per_rank]
        best = None
        for other in range(ep_size):
            if other == busiest:
                continue
            theirs = load[groups[other]]
            delta = mine[:, None] - theirs[None, :]  # moved off the busiest rank
            worst = np.maximum(top - delta, int(sums[other]) + delta)
            # Only swaps that move load off the busiest rank can lower it.
            worst = np.where(delta > 0, worst, top)
            flat = int(worst.argmin())
            value = int(worst.flat[flat])
            if value < top and (best is None or value < best[0]):
                best = (value, other, flat // per_rank, flat % per_rank)
        if best is None:
            break
        _, other, i, j = best
        delta = int(load[groups[busiest, i]] - load[groups[other, j]])
        groups[busiest, i], groups[other, j] = groups[other, j], groups[busiest, i]
        sums[busiest] -= delta
        sums[other] += delta
        swaps += 1
    return groups, swaps


def _pack_from_scratch(load: np.ndarray, ep_size: int, per_rank: int) -> np.ndarray:
    """Heaviest expert first into the least loaded rank that has a free slot."""
    order = np.argsort(-load, kind="stable")
    groups = [[] for _ in range(ep_size)]
    sums = [0] * ep_size
    for expert in order.tolist():
        rank = min(
            (r for r in range(ep_size) if len(groups[r]) < per_rank),
            key=lambda r: (sums[r], r),
        )
        groups[rank].append(expert)
        sums[rank] += int(load[expert])
    return np.array(groups, dtype=np.int64)


def _align_to_current(
    groups: np.ndarray, current: np.ndarray, ep_size: int
) -> np.ndarray:
    """Give each group the rank that already holds most of it, and keep every
    expert that stays on its rank in its slot. Returns ``[ep_size * per_rank]``."""
    per_rank = groups.shape[1]
    current_rank_of = np.empty(current.size, dtype=np.int64)
    current_rank_of[current] = np.arange(current.size) // per_rank
    overlap = np.zeros((ep_size, ep_size), dtype=np.int64)  # [group, rank]
    for g in range(ep_size):
        np.add.at(overlap[g], current_rank_of[groups[g]], 1)
    pairs = sorted(
        ((-int(overlap[g, r]), g, r) for g in range(ep_size) for r in range(ep_size))
    )
    rank_of_group: Dict[int, int] = {}
    taken = set()
    for _, g, r in pairs:
        if g in rank_of_group or r in taken:
            continue
        rank_of_group[g] = r
        taken.add(r)
    result = np.empty_like(current)
    for g, r in rank_of_group.items():
        members = set(groups[g].tolist())
        slots = current[r * per_rank : (r + 1) * per_rank].tolist()
        staying = {e for e in slots if e in members}
        incoming = sorted(members - staying)
        for slot, expert in enumerate(slots):
            result[r * per_rank + slot] = (
                expert if expert in staying else incoming.pop(0)
            )
    return result


def fit_layer(
    load: Sequence[int],
    current: Sequence[int],
    ep_size: int,
    *,
    min_gain: float = 0.03,
    max_swaps: int = 32,
) -> Optional[List[int]]:
    """New physical -> logical map of one layer, or None to keep ``current``.

    ``load`` is the window's routed pairs per logical expert, ``current`` a
    permutation of the logical ids (rank-major slots). Two candidates: swaps
    starting from ``current`` (moves little), and a from-scratch packing refined
    by swaps then aligned to ``current`` (escapes a bad start). The from-scratch
    one is taken only when it is more than 2% better. A layer changes only if
    its busiest rank's load drops by at least ``min_gain``.
    """
    load = np.asarray(load, dtype=np.int64)
    current = np.asarray(current, dtype=np.int64)
    num_experts = current.size
    assert load.size == num_experts and num_experts % ep_size == 0
    per_rank = num_experts // ep_size
    if int(load.sum()) == 0:
        return None
    current_groups = current.reshape(ep_size, per_rank)
    current_max = int(load[current_groups].sum(axis=1).max())

    sticky, _ = _improve_by_swaps(load, current_groups, max_swaps)
    sticky_max = int(load[sticky].sum(axis=1).max())
    scratch, _ = _improve_by_swaps(
        load, _pack_from_scratch(load, ep_size, per_rank), max_swaps
    )
    scratch_max = int(load[scratch].sum(axis=1).max())

    if scratch_max < sticky_max * 0.98:
        best_max, best = scratch_max, _align_to_current(scratch, current, ep_size)
    else:
        best_max, best = sticky_max, sticky.reshape(-1)
    if best_max > current_max * (1.0 - min_gain):
        return None
    if np.array_equal(best, current):
        return None
    return best.tolist()


# ----------------------------------- moving one layer -----------------------------------


@dataclass
class LayerMovePlan:
    """What one rank does to turn ``old`` into ``new`` for one layer. Slots are
    local (0..per_rank). Entries are ordered by logical expert id, the same on
    every rank, so the sends and receives of a rank pair match one to one."""

    local_copies: List[Tuple[int, int]]  # (src slot, dst slot)
    recvs: List[Tuple[int, int, int]]  # (logical id, src rank, dst slot)
    sends: List[Tuple[int, int, int]]  # (logical id, dst rank, src slot)
    dst_slots: List[int]  # slots whose content changes
    # Logical ids that change rank anywhere: every rank splits its transfers
    # into batches by these, so all ranks take the same number of steps.
    cross_rank: List[int]


def plan_layer_move(
    old: Sequence[int], new: Sequence[int], *, rank: int, per_rank: int
) -> LayerMovePlan:
    old_slot = {logical: slot for slot, logical in enumerate(old)}
    assert len(old_slot) == len(old) == len(new), "placement must be a permutation"
    plan = LayerMovePlan([], [], [], [], [])
    for logical, dst in sorted((logical, slot) for slot, logical in enumerate(new)):
        src = old_slot[logical]
        if src == dst:
            continue
        src_rank, dst_rank = src // per_rank, dst // per_rank
        if src_rank != dst_rank:
            plan.cross_rank.append(logical)
        if dst_rank == rank:
            plan.dst_slots.append(dst % per_rank)
            if src_rank == rank:
                plan.local_copies.append((src % per_rank, dst % per_rank))
            else:
                plan.recvs.append((logical, src_rank, dst % per_rank))
        elif src_rank == rank:
            plan.sends.append((logical, dst_rank, src % per_rank))
    return plan


def _is_dense(t: torch.Tensor) -> bool:
    expected = 1
    for stride, size in sorted(zip(t.stride(), t.shape)):
        if size == 1:
            continue
        if stride != expected:
            return False
        expected *= size
    return True


class LayerMover:
    """Moves the routed-expert tensors of one layer in two phases, so a forward
    pass can run between them: ``launch`` stages every changed slot into the
    temp buffers (peer transfers are only started), ``commit`` waits for them
    and copies the staged slots over the weights."""

    def __init__(self, *, rank: int, per_rank: int, group, chunk: int):
        self._rank = rank
        self._per_rank = per_rank
        self._group = group
        self._chunk = max(int(chunk), 1)
        self._temp: Optional[List[torch.Tensor]] = None

    def _temp_buffers(self, weights: List[torch.Tensor]) -> List[torch.Tensor]:
        if self._temp is None:
            # A peer transfer copies storage, not logical elements: the buffer a
            # slot is received into must have the memory layout of the slot it
            # was sent from. MegaMoE weights come out of DeepGEMM's transform as
            # dense but permuted views, so `empty_like` (which keeps the strides
            # of a dense tensor) is required here; a C-contiguous buffer would
            # receive the bytes in the sender's order and read them in its own.
            # Slots that are not dense are sent through a C-contiguous copy.
            self._temp = [
                (
                    torch.empty_like(w)
                    if _is_dense(w[0])
                    else torch.empty_like(w, memory_format=torch.contiguous_format)
                )
                for w in weights
            ]
            assert all(
                t[0].stride() == w[0].stride() or not _is_dense(w[0])
                for t, w in zip(self._temp, weights, strict=True)
            ), "temp buffers must keep the memory layout of dense expert slots"
            logger.info(
                "[FittedPlacement] temp buffers for one layer: %.1f MiB; expert slot "
                "layouts (shape, stride, contiguous, dense): %s",
                sum(t.numel() * t.element_size() for t in self._temp) / 2**20,
                [
                    (
                        tuple(w[0].shape),
                        w[0].stride(),
                        w[0].is_contiguous(),
                        _is_dense(w[0]),
                    )
                    for w in weights
                ],
            )
        assert all(
            t.shape == w.shape and t.dtype == w.dtype
            for t, w in zip(self._temp, weights, strict=True)
        ), "routed expert tensors differ between layers"
        return self._temp

    def batches(self, plan: LayerMovePlan) -> List[Tuple[list, list]]:
        """The peer transfers split by logical id range, as the stock updater
        does, so one submission never carries a whole layer. The ranges come
        from the layer's whole move, not from this rank's share of it: batch i
        is the same range on every rank, possibly empty here."""
        by_range: Dict[int, Tuple[list, list]] = {
            logical // self._chunk: ([], []) for logical in plan.cross_rank
        }
        for item in plan.recvs:
            by_range[item[0] // self._chunk][0].append(item)
        for item in plan.sends:
            by_range[item[0] // self._chunk][1].append(item)
        return [by_range[k] for k in sorted(by_range)]

    def stage_local(self, weights: List[torch.Tensor], plan: LayerMovePlan) -> None:
        temp = self._temp_buffers(weights)
        for src, dst in plan.local_copies:
            for w, t in zip(weights, temp, strict=True):
                t[dst].copy_(w[src])

    def launch(self, weights: List[torch.Tensor], batch: Tuple[list, list]) -> list:
        """Start one batch of peer transfers; returns what ``wait`` needs."""
        temp = self._temp_buffers(weights)
        recvs, sends = batch
        ops, keep = [], []
        # One list ordered by logical id: a rank pair sees its ops in the same order.
        for logical, peer, slot, is_send in sorted(
            [(lg, peer, slot, False) for lg, peer, slot in recvs]
            + [(lg, peer, slot, True) for lg, peer, slot in sends]
        ):
            for w, t in zip(weights, temp, strict=True):
                if is_send:
                    src = w[slot]
                    if not _is_dense(src):
                        src = src.contiguous()
                        keep.append(src)
                    ops.append(P2POp(dist.isend, src, peer, group=self._group))
                else:
                    ops.append(P2POp(dist.irecv, t[slot], peer, group=self._group))
        works = dist.batch_isend_irecv(ops) if ops else []
        return [works, keep]

    @staticmethod
    def wait(handle: list) -> None:
        for work in handle[0]:
            work.wait()
        handle[1].clear()

    def commit(self, weights: List[torch.Tensor], plan: LayerMovePlan) -> None:
        temp = self._temp_buffers(weights)
        for slot in plan.dst_slots:
            for w, t in zip(weights, temp, strict=True):
                w[slot].copy_(t[slot])


def write_layer_placement(metadata, layer_id: int, new: Sequence[int]) -> None:
    """Install ``new`` (physical -> logical, a permutation) as the placement of
    one layer, in place: the captured graphs read these tensors by address."""
    device = metadata.physical_to_logical_map.device
    p2l_cpu = torch.tensor(list(new), dtype=torch.int64)
    l2p_cpu = torch.empty_like(p2l_cpu)
    l2p_cpu[p2l_cpu] = torch.arange(p2l_cpu.numel(), dtype=torch.int64)
    if device.type == "cuda":
        # Pinned and non-blocking: a pageable copy would wait for the forward
        # pass in flight. The host allocator keeps the block until the copy ran.
        both = (
            torch.stack([p2l_cpu, l2p_cpu]).pin_memory().to(device, non_blocking=True)
        )
        p2l, l2p = both[0], both[1]
    else:
        p2l, l2p = p2l_cpu, l2p_cpu
    metadata.physical_to_logical_map[layer_id].copy_(p2l)
    metadata.physical_to_logical_map_cpu[layer_id].copy_(p2l_cpu)
    metadata.logical_to_all_physical_map[layer_id, :, 0].copy_(l2p)
    metadata.logical_to_all_physical_map_cpu[layer_id, :, 0].copy_(l2p_cpu)
    if metadata.logical_to_rank_dispatch_physical_map is not None:
        metadata.logical_to_rank_dispatch_physical_map[layer_id].copy_(l2p)
    for algorithm, (to_physical_map, _) in metadata._mega_gate_maps.items():
        if algorithm == "static":
            to_physical_map[layer_id, ..., 0].copy_(l2p)
        else:
            to_physical_map[layer_id].copy_(
                metadata.logical_to_all_physical_map[layer_id]
            )


# ----------------------------------- the schedule -----------------------------------


class WindowSchedule:
    """When to record, counted in forward passes since the last window end:
    record for ``window`` passes starting at ``interval - window``, later if a
    rebalance is still running then. Pure host logic."""

    def __init__(self, interval: int, window: int):
        assert interval >= 1
        self.interval = int(interval)
        self.window = max(1, min(int(window), self.interval))
        self.step = 0
        self.recording = False
        self._window_end = None

    def advance(self, *, busy: bool) -> Optional[str]:
        """Count one finished pass. Returns "start" when recording begins with
        the next pass, "end" when the pass just finished closed the window."""
        self.step += 1
        if self.recording:
            if self.step >= self._window_end:
                self.recording = False
                self.step = 0
                return "end"
            return None
        if not busy and self.step >= self.interval - self.window:
            self.recording = True
            self._window_end = self.step + self.window
            return "start"
        return None


class FittedPlacementManager:
    def __init__(self, *, get_model: Callable[[], torch.nn.Module]):
        from sglang.srt.eplb.expert_location import (
            get_global_expert_location_metadata,
        )
        from sglang.srt.runtime_context import get_exec, get_parallel

        moe = get_exec().moe
        metadata = get_global_expert_location_metadata()
        assert metadata is not None, "fitted placement needs expert location metadata"
        assert moe.moe_a2a_backend == "megamoe", (
            "SGLANG_EPLB_FITTED_PLACEMENT supports --moe-a2a-backend megamoe only"
        )
        assert moe.ep_num_redundant_experts == 0, (
            "SGLANG_EPLB_FITTED_PLACEMENT is placement only: "
            "use --ep-num-redundant-experts 0"
        )
        assert moe.ep_dispatch_algorithm == "static", (
            "SGLANG_EPLB_FITTED_PLACEMENT needs --ep-dispatch-algorithm static"
        )
        assert moe.elastic_ep_backend is None, "not supported with elastic EP"
        assert envs.SGLANG_OPT_MEGAMOE_FUSED_ROUTING.get(), (
            "SGLANG_EPLB_FITTED_PLACEMENT needs SGLANG_OPT_MEGAMOE_FUSED_ROUTING=1: "
            "the map and the counts live in the fused route-and-stage kernel"
        )
        assert metadata.num_physical_experts == metadata.num_logical_experts
        world_size = dist.get_world_size()
        assert metadata.ep_size == world_size, (
            f"expert ranks must be the world ranks ({metadata.ep_size=} {world_size=})"
        )

        self._get_model = get_model
        self._metadata = metadata
        self._ep_size = metadata.ep_size
        self._num_layers = metadata.num_layers
        self._num_experts = metadata.num_logical_experts
        self._rank = get_parallel().tp_rank
        assert self._rank == dist.get_rank()
        self._min_gain = envs.SGLANG_EPLB_FITTED_MIN_GAIN.get()
        self._min_total_gain = envs.SGLANG_EPLB_FITTED_MIN_TOTAL_GAIN.get()
        self._min_decode_fraction = envs.SGLANG_EPLB_FITTED_MIN_DECODE_FRACTION.get()
        self._min_pairs = envs.SGLANG_EPLB_FITTED_MIN_PAIRS.get()
        self._async_move = envs.SGLANG_EPLB_FITTED_ASYNC_MOVE.get()
        self._freeze = envs.SGLANG_EPLB_FITTED_FREEZE.get()
        self._max_rebalances = envs.SGLANG_EPLB_FITTED_MAX_REBALANCES.get()
        self._fit_layers_per_step = max(1, envs.SGLANG_EPLB_FITTED_FIT_LAYERS.get())
        self._schedule = WindowSchedule(
            interval=moe.eplb_rebalance_num_iterations,
            window=envs.SGLANG_EPLB_FITTED_WINDOW.get(),
        )

        device = metadata.physical_to_logical_map.device
        # Read by the fused route-and-stage kernel of every layer, by address.
        self.counts = torch.zeros(
            (self._num_layers, self._num_experts), dtype=torch.int32, device=device
        )
        self.record_flag = torch.zeros(1, dtype=torch.int32, device=device)
        self._flag_value = False
        self._decode_passes = 0
        self._prefill_passes = 0

        # A communicator of its own: a transfer in flight never shares a queue
        # with anything the forward pass sends.
        self._group = (
            dist.new_group(ranks=list(range(world_size)))
            if envs.SGLANG_EPLB_FITTED_OWN_GROUP.get()
            else None
        )
        self._mover = LayerMover(
            rank=self._rank,
            per_rank=metadata.num_local_physical_experts,
            group=self._group,
            chunk=envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE.get(),
        )
        if envs.SGLANG_EPLB_FITTED_WARM_COMM.get():
            self._warm_communicator(device, world_size)

        self._pipeline = None
        self._disabled_reason: Optional[str] = None
        self._warned_fallback = False
        self.num_rebalances = 0
        logger.info(
            "[FittedPlacement] on: interval=%d window=%d min_gain=%.3f "
            "min_total_gain=%.3f min_decode_fraction=%.2f min_pairs=%d "
            "async_move=%s freeze=%s",
            self._schedule.interval,
            self._schedule.window,
            self._min_gain,
            self._min_total_gain,
            self._min_decode_fraction,
            self._min_pairs,
            self._async_move,
            self._freeze,
        )

    def _warm_communicator(self, device, world_size: int) -> None:
        """Pay the lazy NCCL setup (collective and every peer pair) at start-up,
        not inside the first rebalance."""
        start = time.perf_counter()
        probe = torch.zeros(1, dtype=torch.int64, device=device)
        dist.all_reduce(probe, group=self._group)
        send = torch.zeros(1, dtype=torch.int64, device=device)
        recv = torch.zeros(world_size, dtype=torch.int64, device=device)
        ops = []
        # Rounds of disjoint offsets: in round d every rank sends to rank + d
        # and receives from rank - d, so each rank pair matches within a round.
        for offset in range(1, world_size):
            to_peer = (self._rank + offset) % world_size
            from_peer = (self._rank - offset) % world_size
            ops.append(P2POp(dist.isend, send, to_peer, group=self._group))
            ops.append(
                P2POp(
                    dist.irecv, recv[from_peer : from_peer + 1], from_peer, self._group
                )
            )
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()
        torch.cuda.synchronize(device)
        logger.info(
            "[FittedPlacement] communicator warm-up %.2f s",
            time.perf_counter() - start,
        )

    # ------------------------- interface shared with EPLBManager -------------------------

    def reset_generator(self):
        pass

    def disable_rebalance(self, reason: str):
        self._disabled_reason = reason

    def enable_rebalance(self):
        self._disabled_reason = None

    def rebalance(self):
        return iter(())

    # ------------------------- per layer -------------------------

    def layer_buffers(self, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.counts[layer_id], self.record_flag

    def warn_fallback_once(self, layer_id: int, reason: str) -> None:
        if not self._warned_fallback:
            self._warned_fallback = True
            logger.warning(
                "[FittedPlacement] layer %d left the fused routing path (%s): "
                "its load is not recorded and its map costs an index kernel",
                layer_id,
                reason,
            )

    # ------------------------- per forward pass -------------------------

    def _set_flag(self, value: bool) -> None:
        if value != self._flag_value:
            self._flag_value = value
            self.record_flag.fill_(1 if value else 0)

    def on_forward_pass_start(self, forward_batch) -> None:
        if not self._schedule.recording:
            return
        mode = forward_batch.forward_mode
        decoding = mode.is_decode() or mode.is_target_verify()
        if decoding:
            self._decode_passes += 1
        elif mode.is_extend_or_draft_extend_or_mixed():
            self._prefill_passes += 1
        # Idle passes route nothing and count as neither.
        self._set_flag(decoding)

    def on_forward_pass_end(self) -> None:
        if self._pipeline is not None:
            try:
                next(self._pipeline)
            except StopIteration:
                self._pipeline = None
        event = self._schedule.advance(busy=self._pipeline is not None)
        if event == "start":
            self.counts.zero_()
            self._decode_passes = self._prefill_passes = 0
        elif event == "end":
            self._set_flag(False)
            self._pipeline = self._on_window_end()
            # The reduce and the decision belong to this pass; moves start with the next.
            try:
                next(self._pipeline)
            except StopIteration:
                self._pipeline = None

    # ------------------------- the rebalance -------------------------

    def _reduce_window(self) -> Tuple[np.ndarray, int, int]:
        device = self.counts.device
        packed = torch.cat(
            [
                self.counts.to(torch.int64).flatten(),
                torch.tensor(
                    [self._decode_passes, self._prefill_passes],
                    dtype=torch.int64,
                    device=device,
                ),
            ]
        )
        dist.all_reduce(packed, group=self._group)
        packed = packed.cpu().numpy()
        loads = packed[:-2].reshape(self._num_layers, self._num_experts)
        return loads, int(packed[-2]), int(packed[-1])

    def _on_window_end(self):
        start = time.perf_counter()
        loads, decode_passes, prefill_passes = self._reduce_window()
        current = self._metadata.physical_to_logical_map_cpu.numpy().copy()
        layer_ids = sorted(self._get_model().routed_experts_weights_of_layer.keys())
        active = [layer for layer in layer_ids if int(loads[layer].sum()) > 0]
        before = balancedness(loads[active], current[active], self._ep_size)
        pairs = int(loads.sum())
        min_layer_pairs = min((int(loads[x].sum()) for x in active), default=0)
        passes = decode_passes + prefill_passes
        decode_fraction = decode_passes / passes if passes else 0.0
        reduce_ms = (time.perf_counter() - start) * 1e3

        skip = None
        if self._disabled_reason is not None:
            skip = f"disabled: {self._disabled_reason}"
        elif self._freeze:
            skip = "frozen (SGLANG_EPLB_FITTED_FREEZE)"
        elif 0 < self._max_rebalances <= self.num_rebalances:
            skip = f"{self.num_rebalances} rebalances done, the limit"
        elif not active:
            skip = "no routed traffic in the window"
        elif decode_fraction < self._min_decode_fraction:
            skip = (
                f"decode passes are {decode_fraction:.2f} of the window, below "
                f"{self._min_decode_fraction:.2f}: prefill-dominated"
            )
        elif min_layer_pairs < self._min_pairs:
            skip = f"only {min_layer_pairs} routed pairs in a layer, below {self._min_pairs}"
        if self._rank == 0:
            logger.info(
                "[FittedPlacement] window end: decode_passes=%d prefill_passes=%d "
                "pairs=%d balancedness=%.3f reduce_ms=%.2f%s",
                decode_passes,
                prefill_passes,
                pairs,
                before,
                reduce_ms,
                f" SKIP ({skip})" if skip else "",
            )
        if skip:
            return
        yield

        # Phase 1, fit only: a few layers per pass, on the host while the GPU
        # runs the pass. Nothing moves until every layer is fitted.
        stats = dict(layers=0, slots=0, steps=0, host_ms=0.0, max_ms=0.0, fit_ms=0.0)
        planned = current.copy()
        changed: List[int] = []
        todo = list(active)
        while todo:
            tick = time.perf_counter()
            for layer_id in todo[: self._fit_layers_per_step]:
                new = fit_layer(
                    loads[layer_id],
                    current[layer_id],
                    self._ep_size,
                    min_gain=self._min_gain,
                )
                if new is not None:
                    planned[layer_id] = new
                    changed.append(layer_id)
            todo = todo[self._fit_layers_per_step :]
            stats["fit_ms"] += (time.perf_counter() - tick) * 1e3
            yield

        # The churn guard: the whole rearrangement must pay on the window it
        # was fitted on, or nothing moves. Traffic drifts; a placement that is
        # a few percent off is cheaper to keep than to chase.
        after = balancedness(loads[active], planned[active], self._ep_size)
        total_gain = 1.0 - before / after if after > 0 else 0.0
        if not changed or total_gain < self._min_total_gain:
            if self._rank == 0:
                logger.info(
                    "[FittedPlacement] kept: predicted balancedness %.3f -> %.3f "
                    "(busiest-rank load -%.1f%%, below %.1f%%), %d layers would "
                    "change, fit_ms=%.2f",
                    before,
                    after,
                    100 * total_gain,
                    100 * self._min_total_gain,
                    len(changed),
                    stats["fit_ms"],
                )
            return

        # Phase 2, one changed layer per pass.
        weights_of_layer = self._get_model().routed_experts_weights_of_layer
        per_rank = self._metadata.num_local_physical_experts
        pending = None  # (layer_id, weights, plan, new map, remaining batches, handle)
        todo = list(changed)
        while todo or pending is not None:
            tick = time.perf_counter()
            if pending is not None:
                layer_id, weights, plan, new, batches, handle = pending
                self._mover.wait(handle)
                if batches:
                    handle = self._mover.launch(weights, batches.pop(0))
                    pending = (layer_id, weights, plan, new, batches, handle)
                else:
                    self._mover.commit(weights, plan)
                    write_layer_placement(self._metadata, layer_id, new)
                    pending = None
            if pending is None and todo:
                layer_id = todo.pop(0)
                new = planned[layer_id].tolist()
                plan = plan_layer_move(
                    current[layer_id].tolist(), new, rank=self._rank, per_rank=per_rank
                )
                stats["layers"] += 1
                stats["slots"] += int((planned[layer_id] != current[layer_id]).sum())
                weights = list(weights_of_layer[layer_id])
                self._mover.stage_local(weights, plan)
                batches = self._mover.batches(plan)
                if self._async_move:
                    handle = (
                        self._mover.launch(weights, batches.pop(0))
                        if batches
                        else [[], []]
                    )
                    pending = (layer_id, weights, plan, new, batches, handle)
                else:
                    # Finish the layer inside this pass: the transfers start
                    # after the pass in flight and end before the next one is
                    # launched, so they never share the GPU with a MegaMoE
                    # kernel (see SGLANG_EPLB_FITTED_ASYNC_MOVE).
                    for batch in batches:
                        self._mover.wait(self._mover.launch(weights, batch))
                    self._mover.commit(weights, plan)
                    write_layer_placement(self._metadata, layer_id, new)
            spent = (time.perf_counter() - tick) * 1e3
            stats["steps"] += 1
            stats["host_ms"] += spent
            stats["max_ms"] = max(stats["max_ms"], spent)
            if todo or pending is not None:
                yield

        self.num_rebalances += 1
        if self._rank == 0:
            logger.info(
                "[FittedPlacement] rebalance %d done: layers_changed=%d/%d "
                "slots_moved=%d steps=%d host_ms_total=%.2f host_ms_max_step=%.2f "
                "fit_ms=%.2f balancedness %.3f -> %.3f (predicted on the window)",
                self.num_rebalances,
                stats["layers"],
                len(active),
                stats["slots"],
                stats["steps"],
                stats["host_ms"],
                stats["max_ms"],
                stats["fit_ms"],
                before,
                after,
            )
