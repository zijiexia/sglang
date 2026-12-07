"""Placement-only EPLB (eplb/fitted_placement.py): the fit, the recording
window, and the two-phase move of one layer across simulated ranks."""

import queue
import threading
import unittest
from collections import defaultdict, deque
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.eplb import fitted_placement as fp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

EP, PER, E = 4, 8, 32


def _skewed_load(seed, num_experts=E):
    rng = np.random.default_rng(seed)
    load = (rng.pareto(1.2, num_experts) * 100).astype(np.int64) + 1
    return load


def _max_rank(load, placement, ep_size=EP):
    return int(fp.rank_loads(np.asarray(load), np.asarray(placement), ep_size).max())


class TestFitLayer(CustomTestCase):
    def test_result_is_a_permutation_and_lowers_the_busiest_rank(self):
        for seed in range(20):
            load = _skewed_load(seed)
            current = list(range(E))
            new = fp.fit_layer(load, current, EP, min_gain=0.0)
            if new is None:
                continue
            self.assertEqual(sorted(new), current)
            self.assertLess(_max_rank(load, new), _max_rank(load, current))

    def test_reaches_the_bound_when_it_is_reachable(self):
        # 4 heavy experts on one rank, the rest equal: one heavy expert per rank is optimal.
        load = np.full(E, 10, dtype=np.int64)
        load[:4] = 1000
        new = fp.fit_layer(load, list(range(E)), EP, min_gain=0.0)
        self.assertEqual(_max_rank(load, new), 1000 + 7 * 10)

    def test_fitted_placement_is_kept(self):
        for seed in range(10):
            load = _skewed_load(seed)
            first = fp.fit_layer(load, list(range(E)), EP, min_gain=0.0)
            if first is None:
                continue
            self.assertIsNone(fp.fit_layer(load, first, EP, min_gain=0.03))

    def test_min_gain_blocks_small_improvements(self):
        load = np.full(E, 100, dtype=np.int64)
        load[0] = 104  # rank 0 is 0.5% above the others
        load[8] = 96
        self.assertIsNone(fp.fit_layer(load, list(range(E)), EP, min_gain=0.03))
        self.assertIsNotNone(fp.fit_layer(load, list(range(E)), EP, min_gain=0.0))

    def test_no_traffic_keeps_the_layer(self):
        self.assertIsNone(fp.fit_layer(np.zeros(E, dtype=np.int64), list(range(E)), EP))

    def test_small_drift_moves_few_experts(self):
        load = _skewed_load(3)
        fitted = fp.fit_layer(load, list(range(E)), EP, min_gain=0.0)
        drifted = load.copy()
        hot = int(np.argsort(load)[-2])
        drifted[hot] = drifted[hot] * 3
        again = fp.fit_layer(drifted, fitted, EP, min_gain=0.0)
        if again is not None:
            moved = sum(a != b for a, b in zip(again, fitted))
            self.assertLessEqual(moved, E // 2)
            self.assertLess(_max_rank(drifted, again), _max_rank(drifted, fitted))

    def test_deterministic(self):
        load = _skewed_load(7)
        a = fp.fit_layer(load, list(range(E)), EP, min_gain=0.0)
        b = fp.fit_layer(load.copy(), list(range(E)), EP, min_gain=0.0)
        self.assertEqual(a, b)

    def test_align_keeps_staying_experts_in_their_slots(self):
        current = np.arange(E)
        groups = current.reshape(EP, PER).copy()
        groups[0, 0], groups[1, 0] = groups[1, 0], groups[0, 0]
        groups = groups[[2, 0, 3, 1]]  # groups come back in another order
        aligned = fp._align_to_current(groups, current, EP)
        self.assertEqual(int((aligned != current).sum()), 2)

    def test_balancedness(self):
        loads = np.array([[4, 0, 0, 0], [1, 1, 1, 1]], dtype=np.int64)
        maps = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
        # layer 0: mean 2, max 4; layer 1: mean 2, max 2.
        self.assertAlmostEqual(fp.balancedness(loads, maps, 2), 4 / 6)


class TestWindowSchedule(CustomTestCase):
    def test_records_the_tail_of_each_interval(self):
        schedule = fp.WindowSchedule(interval=10, window=3)
        recorded, events = [], []
        for step in range(30):
            recorded.append(schedule.recording)  # state seen by this pass
            event = schedule.advance(busy=False)
            if event:
                events.append((step, event))
        self.assertEqual(
            events,
            [
                (6, "start"),
                (9, "end"),
                (16, "start"),
                (19, "end"),
                (26, "start"),
                (29, "end"),
            ],
        )
        self.assertEqual(
            [i for i, r in enumerate(recorded) if r], [7, 8, 9, 17, 18, 19, 27, 28, 29]
        )

    def test_window_waits_for_a_running_rebalance(self):
        schedule = fp.WindowSchedule(interval=6, window=4)
        events = []
        for step in range(12):
            event = schedule.advance(busy=step < 5)
            if event:
                events.append((step, event))
        # The window would start after pass 1; the rebalance runs until pass 4.
        self.assertEqual(events, [(5, "start"), (9, "end"), (11, "start")])

    def test_window_is_clamped_to_the_interval(self):
        schedule = fp.WindowSchedule(interval=5, window=100)
        self.assertEqual(schedule.window, 5)


class _FakeWork:
    def __init__(self, fn):
        self._fn = fn

    def wait(self):
        self._fn()


def _storage(t):
    """The tensor's elements in memory order, as a flat view: what a peer
    transfer actually moves. Only dense tensors can be sent."""
    order = sorted(range(t.dim()), key=lambda d: -t.stride(d))
    flat = t.permute(order)
    assert flat.is_contiguous(), "a P2P transfer needs a dense tensor"
    return flat.reshape(-1)


class _FakeTransport:
    """FIFO per ordered rank pair, like a P2P communicator: it moves storage,
    not logical elements. ``rank`` is set by the test before each rank's calls."""

    def __init__(self):
        self.rank = None
        self.queues = defaultdict(deque)

    def batch_isend_irecv(self, ops):
        works = []
        for op in ops:
            if op.op is dist.isend:
                self.queues[(self.rank, op.peer)].append(_storage(op.tensor).clone())
                works.append(_FakeWork(lambda: None))
            else:
                key = (op.peer, self.rank)
                works.append(
                    _FakeWork(
                        lambda key=key, t=op.tensor: _storage(t).copy_(
                            self.queues[key].popleft()
                        )
                    )
                )
        return works


class _BlockingTransport:
    """One thread per rank: a receive waits for the peer's send, as a blocking
    P2P wait does."""

    def __init__(self):
        self.local = threading.local()
        self.queues = defaultdict(queue.Queue)

    def batch_isend_irecv(self, ops):
        works = []
        rank = self.local.rank
        for op in ops:
            if op.op is dist.isend:
                self.queues[(rank, op.peer)].put(_storage(op.tensor).clone())
                works.append(_FakeWork(lambda: None))
            else:
                q = self.queues[(op.peer, rank)]
                works.append(
                    _FakeWork(
                        lambda q=q, t=op.tensor: _storage(t).copy_(q.get(timeout=20))
                    )
                )
        return works


class TestLayerMove(CustomTestCase):
    @staticmethod
    def _expert_block(logical):
        # [n, 3, 4]: every element differs, so a transposed slot is visible.
        n = logical.numel()
        return logical.view(n, 1, 1) * 100 + torch.arange(12.0).view(1, 3, 4)

    def _weights(self):
        # Per expert: a C-contiguous block; the same block stored permuted
        # (dense, not contiguous: the layout DeepGEMM's MegaMoE transform
        # returns); a strided, non-dense one; and a scalar.
        ids = torch.arange(E, dtype=torch.float32)
        out = []
        for r in range(EP):
            mine = ids[r * PER : (r + 1) * PER]
            block = self._expert_block(mine)
            permuted = block.permute(0, 2, 1).contiguous().permute(0, 2, 1)
            strided = torch.zeros(PER, 3, 8)[:, :, ::2]
            strided.copy_(block)
            assert not permuted[0].is_contiguous() and fp._is_dense(permuted[0])
            assert not fp._is_dense(strided[0])
            out.append([block.clone(), permuted, strided, (1000 + mine).clone()])
        return out

    def _run(self, old, new, chunk):
        weights = self._weights()  # the layout `old` = identity is assumed below
        transport = _FakeTransport()
        movers = [
            fp.LayerMover(rank=r, per_rank=PER, group=None, chunk=chunk)
            for r in range(EP)
        ]
        plans = [fp.plan_layer_move(old, new, rank=r, per_rank=PER) for r in range(EP)]
        with (
            mock.patch.object(
                fp.dist, "batch_isend_irecv", transport.batch_isend_irecv
            ),
            mock.patch.object(
                fp,
                "P2POp",
                lambda op, tensor, peer, group=None: SimpleNamespace(
                    op=op, tensor=tensor, peer=peer
                ),
            ),
        ):
            batches = [movers[r].batches(plans[r]) for r in range(EP)]
            num_batches = {len(b) for b in batches}
            self.assertEqual(len(num_batches), 1, "every rank takes the same steps")
            for r in range(EP):
                movers[r].stage_local(weights[r], plans[r])
            # Every rank launches a batch, a forward pass may run, then every rank waits.
            for i in range(max(num_batches, default=0)):
                handles = []
                for r in range(EP):
                    transport.rank = r
                    handles.append(movers[r].launch(weights[r], batches[r][i]))
                # Weights are untouched until the commit.
                for r in range(EP):
                    self.assertTrue(
                        torch.equal(
                            weights[r][3], 1000 + torch.arange(r * PER, (r + 1) * PER)
                        )
                    )
                for r in range(EP):
                    transport.rank = r
                    movers[r].wait(handles[r])
            for r in range(EP):
                movers[r].commit(weights[r], plans[r])
        self.assertTrue(all(len(q) == 0 for q in transport.queues.values()))
        return weights

    def _check(self, weights, new):
        for r in range(EP):
            expect = torch.tensor(new[r * PER : (r + 1) * PER], dtype=torch.float32)
            block = self._expert_block(expect)
            for i, name in enumerate(("contiguous", "permuted", "strided")):
                self.assertTrue(torch.equal(weights[r][i], block), name)
            self.assertTrue(torch.equal(weights[r][3], 1000 + expect))

    def test_random_permutations(self):
        old = list(range(E))
        for seed in range(8):
            new = np.random.default_rng(seed).permutation(E).tolist()
            for chunk in (4, 32):
                with self.subTest(seed=seed, chunk=chunk):
                    self._check(self._run(old, new, chunk), new)

    def test_swap_within_a_rank_and_across_ranks(self):
        new = list(range(E))
        new[0], new[1] = new[1], new[0]  # same rank
        new[2], new[30] = new[30], new[2]  # rank 0 <-> rank 3
        self._check(self._run(list(range(E)), new, 32), new)

    def test_unchanged_layer_plans_nothing(self):
        plan = fp.plan_layer_move(list(range(E)), list(range(E)), rank=1, per_rank=PER)
        self.assertEqual(
            (
                plan.local_copies,
                plan.recvs,
                plan.sends,
                plan.dst_slots,
                plan.cross_rank,
            ),
            ([], [], [], [], []),
        )

    def test_fit_then_move(self):
        load = _skewed_load(11)
        new = fp.fit_layer(load, list(range(E)), EP, min_gain=0.0)
        self._check(self._run(list(range(E)), new, 8), new)


class _Mode:
    def __init__(self, kind):
        self.kind = kind

    def is_decode(self):
        return self.kind == "decode"

    def is_target_verify(self):
        return self.kind == "verify"

    def is_extend_or_draft_extend_or_mixed(self):
        return self.kind == "extend"


class TestManagerAcrossRanks(CustomTestCase):
    """All ranks of one process group in one thread: the window, the guard, and
    the per-layer commit with a forward pass between launch and commit."""

    LAYERS = 3

    def _manager(self, rank, weights, **overrides):
        identity = torch.arange(E).repeat(self.LAYERS, 1)
        l2p_all = torch.full((self.LAYERS, E, E), -1, dtype=torch.int64)
        l2p_all[:, :, 0] = identity
        metadata = SimpleNamespace(
            physical_to_logical_map=identity.clone(),
            physical_to_logical_map_cpu=identity.clone(),
            logical_to_all_physical_map=l2p_all.clone(),
            logical_to_all_physical_map_cpu=l2p_all.clone(),
            logical_to_rank_dispatch_physical_map=identity.clone(),
            num_local_physical_experts=PER,
            _mega_gate_maps={},
        )
        manager = fp.FittedPlacementManager.__new__(fp.FittedPlacementManager)
        model = SimpleNamespace(routed_experts_weights_of_layer=weights)
        manager.__dict__.update(
            _get_model=lambda: model,
            _metadata=metadata,
            _ep_size=EP,
            _num_layers=self.LAYERS,
            _num_experts=E,
            _rank=rank,
            _min_gain=0.03,
            _min_total_gain=0.05,
            _min_decode_fraction=0.5,
            _min_pairs=1,
            _async_move=True,
            _freeze=False,
            _max_rebalances=0,
            _fit_layers_per_step=1,
            _schedule=fp.WindowSchedule(interval=20, window=5),
            counts=torch.zeros((self.LAYERS, E), dtype=torch.int32),
            record_flag=torch.zeros(1, dtype=torch.int32),
            _flag_value=False,
            _decode_passes=0,
            _prefill_passes=0,
            _group=None,
            _mover=fp.LayerMover(rank=rank, per_rank=PER, group=None, chunk=8),
            _pipeline=None,
            _disabled_reason=None,
            _warned_fallback=False,
            num_rebalances=0,
        )
        manager.__dict__.update(overrides)
        return manager

    def _run(self, kinds, passes, load, threaded=False, **overrides):
        """``kinds[rank]`` is the forward mode of that rank's passes; ``load`` the
        logical pairs one recorded pass adds per layer on each rank."""
        ids = torch.arange(E, dtype=torch.float32)
        weights = [
            {
                layer: [(100 * layer + ids[r * PER : (r + 1) * PER]).clone()]
                for layer in range(self.LAYERS)
            }
            for r in range(EP)
        ]
        managers = [self._manager(r, weights[r], **overrides) for r in range(EP)]
        transport = _BlockingTransport() if threaded else _FakeTransport()
        recorded_passes = [0] * EP

        def end_pass(r, errors):
            try:
                transport.local.rank = r
                managers[r].on_forward_pass_end()
            except Exception as e:  # noqa: BLE001
                errors.append(e)

        def all_reduce(tensor, group=None):
            # Every rank holds the same counts in this test, plus its own two pass counters.
            total = sum(
                torch.cat(
                    [
                        m.counts.to(torch.int64).flatten(),
                        torch.tensor([m._decode_passes, m._prefill_passes]),
                    ]
                )
                for m in managers
            )
            tensor.copy_(total)

        mid_move_checked = False
        with (
            mock.patch.object(
                fp.dist, "batch_isend_irecv", transport.batch_isend_irecv
            ),
            mock.patch.object(fp.dist, "all_reduce", all_reduce),
            mock.patch.object(
                fp,
                "P2POp",
                lambda op, tensor, peer, group=None: SimpleNamespace(
                    op=op, tensor=tensor, peer=peer
                ),
            ),
        ):
            for _ in range(passes):
                for r, manager in enumerate(managers):
                    transport.rank = r
                    manager.on_forward_pass_start(
                        SimpleNamespace(forward_mode=_Mode(kinds[r]))
                    )
                # The forward pass: the kernel counts where the flag is set, and
                # every layer of every rank must be consistent with its own map.
                for r, manager in enumerate(managers):
                    if int(manager.record_flag) == 1:
                        manager.counts += load.to(torch.int32)
                        recorded_passes[r] += 1
                    for layer in range(self.LAYERS):
                        mine = manager._metadata.physical_to_logical_map[layer][
                            r * PER : (r + 1) * PER
                        ]
                        self.assertTrue(
                            torch.equal(
                                weights[r][layer][0], 100 * layer + mine.float()
                            )
                        )
                    mid_move_checked |= manager._pipeline is not None
                if threaded:
                    # The window-end reduce is a collective: every rank is in it
                    # before any rank leaves. Serial here, the moves in threads.
                    errors = []
                    threads = [
                        threading.Thread(target=end_pass, args=(r, errors))
                        for r in range(EP)
                    ]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(timeout=30)
                    self.assertFalse(any(t.is_alive() for t in threads), "deadlock")
                    self.assertEqual(errors, [])
                else:
                    for r, manager in enumerate(managers):
                        transport.rank = r
                        manager.on_forward_pass_end()
        maps = [m._metadata.physical_to_logical_map for m in managers]
        for other in maps[1:]:
            self.assertTrue(torch.equal(other, maps[0]))
        return managers, recorded_passes, mid_move_checked

    def _hot_load(self):
        load = torch.ones((self.LAYERS, E), dtype=torch.int64)
        load[0, :4] = 500  # layer 0: four hot experts on rank 0
        load[2, 8:10] = 300  # layer 2: two hot experts on rank 1
        return load

    def test_window_fit_and_commit(self):
        managers, recorded, mid_move = self._run(["decode"] * EP, 66, self._hot_load())
        self.assertTrue(mid_move, "forward passes ran while layers were moving")
        # Passes 16..20 of each interval record; the first interval fits layers 0 and 2.
        self.assertEqual(recorded, [15] * EP)
        placement = managers[0]._metadata.physical_to_logical_map
        self.assertFalse(torch.equal(placement[0], torch.arange(E)))
        self.assertTrue(torch.equal(placement[1], torch.arange(E)))
        self.assertFalse(torch.equal(placement[2], torch.arange(E)))
        hot_ranks = {int((placement[0] == e).nonzero()) // PER for e in range(4)}
        self.assertEqual(len(hot_ranks), 4, "one hot expert per rank")
        # Fitted after the first window: the later windows move nothing.
        self.assertEqual([m.num_rebalances for m in managers], [1] * EP)
        dispatch = managers[1]._metadata.logical_to_rank_dispatch_physical_map
        for layer in range(self.LAYERS):
            self.assertTrue(
                torch.equal(placement[layer][dispatch[layer]], torch.arange(E))
            )

    def test_blocking_move_matches_async_move(self):
        # The default: every layer is moved inside one pass end, each rank
        # waiting for its peers. One thread per rank.
        a, _, _ = self._run(["decode"] * EP, 30, self._hot_load())
        b, recorded, mid_move = self._run(
            ["decode"] * EP, 30, self._hot_load(), threaded=True, _async_move=False
        )
        self.assertEqual(recorded, [5] * EP)
        self.assertEqual([m.num_rebalances for m in b], [1] * EP)
        self.assertTrue(
            torch.equal(
                a[0]._metadata.physical_to_logical_map,
                b[0]._metadata.physical_to_logical_map,
            )
        )
        self.assertFalse(
            torch.equal(
                b[0]._metadata.physical_to_logical_map,
                torch.arange(E).repeat(self.LAYERS, 1),
            )
        )

    def test_small_predicted_gain_moves_nothing(self):
        # Every layer could shave 4.5% off its busiest rank (above the per-layer
        # 3%), but the whole rearrangement is below the 5% total guard.
        load = torch.full((self.LAYERS, E), 100, dtype=torch.int64)
        load[:, :2] = 140  # rank 0: 880 against 800; one swap gives 840 / 840
        managers, recorded, _ = self._run(["decode"] * EP, 30, load)
        self.assertEqual(recorded, [5] * EP)
        self.assertEqual([m.num_rebalances for m in managers], [0] * EP)
        self.assertTrue(
            torch.equal(
                managers[0]._metadata.physical_to_logical_map,
                torch.arange(E).repeat(self.LAYERS, 1),
            )
        )
        # The same window moves once the guard allows it.
        managers, _, _ = self._run(
            ["decode"] * EP, 30, load, _min_total_gain=0.0, _min_gain=0.0
        )
        self.assertEqual([m.num_rebalances for m in managers], [1] * EP)

    def test_prefill_dominated_window_is_not_used(self):
        # Three of four ranks prefill: nothing they route is counted, and the
        # window (25% decode passes) is below the 50% guard.
        kinds = ["decode", "extend", "extend", "extend"]
        managers, recorded, _ = self._run(kinds, 30, self._hot_load())
        self.assertEqual(recorded, [5, 0, 0, 0])
        self.assertEqual([m.num_rebalances for m in managers], [0] * EP)
        self.assertTrue(
            torch.equal(
                managers[0]._metadata.physical_to_logical_map,
                torch.arange(E).repeat(self.LAYERS, 1),
            )
        )

    def test_verify_passes_count_as_decode_and_idle_as_neither(self):
        kinds = ["verify", "verify", "idle", "idle"]
        managers, recorded, _ = self._run(kinds, 30, self._hot_load())
        self.assertEqual(recorded, [5, 5, 0, 0])
        self.assertEqual([m.num_rebalances for m in managers], [1] * EP)

    def test_rebalance_limit(self):
        # The traffic changes after the first fit; with a limit of one the
        # placement of the first fit stays.
        first, _, _ = self._run(["decode"] * EP, 30, self._hot_load())
        load = self._hot_load()
        managers, _, _ = self._run(
            ["decode"] * EP, 66, load, _max_rebalances=1, _min_total_gain=0.0
        )
        self.assertEqual([m.num_rebalances for m in managers], [1] * EP)
        self.assertTrue(
            torch.equal(
                managers[0]._metadata.physical_to_logical_map,
                first[0]._metadata.physical_to_logical_map,
            )
        )

    def test_freeze_records_but_never_moves(self):
        managers, recorded, _ = self._run(
            ["decode"] * EP, 30, self._hot_load(), _freeze=True
        )
        self.assertEqual(recorded, [5] * EP)
        self.assertEqual([m.num_rebalances for m in managers], [0] * EP)


class TestWriteLayerPlacement(CustomTestCase):
    def test_rows_of_one_layer_are_replaced_in_place(self):
        layers = 3
        identity = torch.arange(E).repeat(layers, 1)
        l2p_all = torch.full((layers, E, E), -1, dtype=torch.int64)
        l2p_all[:, :, 0] = identity
        metadata = SimpleNamespace(
            physical_to_logical_map=identity.clone(),
            physical_to_logical_map_cpu=identity.clone(),
            logical_to_all_physical_map=l2p_all.clone(),
            logical_to_all_physical_map_cpu=l2p_all.clone(),
            logical_to_rank_dispatch_physical_map=identity.clone(),
            _mega_gate_maps={},
        )
        dispatch_row = metadata.logical_to_rank_dispatch_physical_map[1]
        address = dispatch_row.data_ptr()
        new = np.random.default_rng(0).permutation(E).tolist()
        fp.write_layer_placement(metadata, 1, new)
        self.assertEqual(
            metadata.logical_to_rank_dispatch_physical_map[1].data_ptr(), address
        )
        self.assertEqual(metadata.physical_to_logical_map[1].tolist(), new)
        self.assertEqual(metadata.physical_to_logical_map_cpu[1].tolist(), new)
        # dispatch[logical] is the slot that now holds it.
        for logical in range(E):
            self.assertEqual(new[int(dispatch_row[logical])], logical)
        self.assertTrue(
            torch.equal(metadata.logical_to_all_physical_map[1, :, 0], dispatch_row)
        )
        self.assertTrue(torch.all(metadata.logical_to_all_physical_map[1, :, 1:] == -1))
        for other in (0, 2):
            self.assertTrue(
                torch.equal(metadata.physical_to_logical_map[other], identity[other])
            )
            self.assertTrue(
                torch.equal(
                    metadata.logical_to_rank_dispatch_physical_map[other],
                    identity[other],
                )
            )


if __name__ == "__main__":
    unittest.main()
