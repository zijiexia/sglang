import unittest

from sglang.srt.layers.attention.minimax_sparse_ops import msa_stream_k as sk
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CTAS = 152  # SMs of a B300
QUERY_LEN = 8
KV_HEADS = 4


def _works(schedule):
    """(cta, item, begin, end, segment, count) of every work of a schedule."""
    out = []
    for cta, packed in enumerate(schedule.work_range):
        begin, end = packed & 0xFFFFFFFF, packed >> 32
        for work in range(begin, end):
            info = schedule.work_info[work]
            query, head, request = info >> 32, (info >> 16) & 0xFFFF, info & 0xFFFF
            item = (request * QUERY_LEN + query) * KV_HEADS + head
            out.append(
                (
                    cta,
                    item,
                    schedule.kv_begin[work],
                    schedule.kv_end[work],
                    schedule.split_idx[work],
                    schedule.split_count[work],
                )
            )
    return out


class TestMiniMaxMsaStreamKTail(CustomTestCase):
    def _check(self, requests, ctas=CTAS):
        schedule = sk.build_contiguous_schedule(requests, QUERY_LEN, KV_HEADS, ctas)
        num_items = requests * QUERY_LEN * KV_HEADS
        if num_items % ctas == 0:
            self.assertIsNone(schedule)
            return None
        if schedule is None:
            return None
        works = _works(schedule)
        self.assertEqual(len(schedule.work_range), ctas)
        # The work ranges tile the work arrays in CTA order.
        position = 0
        for packed in schedule.work_range:
            self.assertEqual(packed & 0xFFFFFFFF, position)
            position = packed >> 32
        self.assertEqual(position, len(schedule.work_info))

        by_item = {}
        for cta, item, begin, end, segment, count in works:
            self.assertLess(begin, end)
            by_item.setdefault(item, []).append((segment, begin, end, count, cta))
        # Every item is covered exactly once, by segments numbered in KV order.
        self.assertEqual(sorted(by_item), list(range(num_items)))
        for item, pieces in by_item.items():
            pieces.sort()
            self.assertEqual([p[0] for p in pieces], list(range(len(pieces))))
            self.assertEqual(pieces[0][1], 0)
            self.assertEqual(pieces[-1][2], sk.TILES_PER_ITEM)
            for left, right in zip(pieces, pieces[1:]):
                self.assertEqual(left[2], right[1])
            self.assertTrue(all(p[3] == len(pieces) for p in pieces))
            self.assertLessEqual(len(pieces), sk.MAX_SEGMENTS)
            # An item's segments merge across CTAs, never inside one.
            self.assertEqual(len({p[4] for p in pieces}), len(pieces))
            if item < schedule.first_tail_item:
                self.assertEqual(len(pieces), 1)
        self.assertEqual(schedule.first_tail_item + schedule.tail_items, num_items)
        self.assertEqual(schedule.max_segments, max(len(p) for p in by_item.values()))
        return schedule, works

    def test_every_batch_is_covered_once(self):
        for requests in range(1, 65):
            self._check(requests)
        for ctas in (1, 7, 132, 148, 160):
            for requests in (1, 5, 17, 18, 33):
                self._check(requests, ctas)

    def test_tail_is_balanced_across_ctas(self):
        """17 requests on 152 SMs: 3 whole waves and 88 leftover items, which the
        package runs as a fourth whole wave on a direct grid."""
        schedule, works = self._check(17)
        self.assertEqual((schedule.first_tail_item, schedule.tail_items), (456, 88))
        load = [0] * CTAS
        partial = [0] * CTAS
        for cta, item, begin, end, _, _ in works:
            load[cta] += end - begin
            partial[cta] += item >= schedule.first_tail_item
        ideal = 17 * QUERY_LEN * KV_HEADS * sk.TILES_PER_ITEM / CTAS
        self.assertLessEqual(max(load) - ideal, sk.MIN_SEGMENT_TILES + 1)
        self.assertLess(max(load), 4 * sk.TILES_PER_ITEM)
        self.assertLessEqual(max(partial), 2)
        self.assertLessEqual(schedule.max_segments, 3)

    def test_short_segments_snap_to_item_boundaries(self):
        for requests in range(5, 49):
            checked = self._check(requests)
            if checked is None:
                continue
            for _, _, begin, end, _, count in checked[1]:
                if count > 1:
                    self.assertGreaterEqual(end - begin, sk.MIN_SEGMENT_TILES)

    def test_whole_schedule_is_the_direct_grid_work(self):
        for requests in (3, 17, 18, 19, 23):
            schedule = sk.build_whole_schedule(requests, QUERY_LEN, KV_HEADS, CTAS)
            works = _works(schedule)
            num_items = requests * QUERY_LEN * KV_HEADS
            self.assertEqual(sorted(w[1] for w in works), list(range(num_items)))
            for cta, item, begin, end, segment, count in works:
                self.assertEqual((begin, end, segment, count), (0, 16, 0, 1))
                self.assertEqual(item % CTAS, cta)
            self.assertEqual(schedule.max_segments, 1)
            self.assertEqual(schedule.tail_items, 0)
            per_cta = [(p >> 32) - (p & 0xFFFFFFFF) for p in schedule.work_range]
            self.assertLessEqual(max(per_cta) - min(per_cta), 1)

    def test_mode_selection(self):
        def select(mode, requests):
            return sk.select_schedule(mode, requests, QUERY_LEN, KV_HEADS, CTAS)

        # 16 requests: 512 items = 3 waves + 56, which the package already cuts in two.
        self.assertEqual(sk.package_tail_mode(512, CTAS), "uniform")
        for mode in ("whole", "cut"):
            self.assertIsNone(select(mode, 16))
        self.assertGreater(select("cut-all", 16).max_segments, 1)
        # 17 and 18 requests: 88 and 120 leftover items, direct grid in the package.
        for requests in (17, 18):
            self.assertEqual(sk.package_tail_mode(requests * 32, CTAS), "direct")
            self.assertEqual(select("whole", requests).max_segments, 1)
            self.assertGreater(select("cut", requests).max_segments, 1)
        # 19 requests: 608 items are exactly four waves; nothing to cut.
        self.assertEqual(sk.package_tail_mode(608, CTAS), "direct")
        self.assertIsNone(select("cut", 19))
        self.assertIsNone(select("cut-all", 19))
        self.assertEqual(select("whole", 19).tail_items, 0)
        self.assertIsNone(select("off", 17))
        with self.assertRaises(ValueError):
            select("on", 17)


if __name__ == "__main__":
    unittest.main()
