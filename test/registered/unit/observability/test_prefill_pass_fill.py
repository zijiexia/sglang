import unittest

from sglang.srt.observability.prefill_pass_fill import (
    UNDERFILL_REASONS,
    PrefillPassFill,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPrefillPassFill(CustomTestCase):
    def test_full_pass_has_no_reason_even_after_a_stop(self):
        fill = PrefillPassFill(8192)
        fill.stopped("memory")
        self.assertIsNone(fill.reason(8192))
        # Page rounding leaves a full pass a little under the budget.
        self.assertIsNone(fill.reason(8000))
        self.assertEqual(fill.reason(7900), "memory")

    def test_first_stop_wins_over_later_stops_and_skips(self):
        fill = PrefillPassFill(8192)
        fill.skipped("prefetch_pending")
        fill.skipped("prefetch_pending")
        fill.stopped("memory")
        fill.stopped("rows")
        self.assertEqual(fill.reason(4096), "memory")

    def test_most_frequent_skip_is_reported_without_a_stop(self):
        fill = PrefillPassFill(8192)
        fill.skipped("other_skip")
        fill.skipped("prefetch_pending")
        fill.skipped("prefetch_pending")
        self.assertEqual(fill.reason(0), "prefetch_pending")

    def test_skip_tie_is_broken_by_name(self):
        for order in (
            ("staging_pending", "other_skip"),
            ("other_skip", "staging_pending"),
        ):
            fill = PrefillPassFill(8192)
            for reason in order:
                fill.skipped(reason)
            self.assertEqual(fill.reason(0), "other_skip")

    def test_scan_without_stop_or_skip_is_an_empty_queue(self):
        self.assertEqual(PrefillPassFill(8192).reason(2048), "queue_empty")

    def test_no_token_budget_reports_nothing(self):
        fill = PrefillPassFill(None)
        fill.stopped("memory")
        self.assertIsNone(fill.reason(10))

    def test_reasons_are_registered(self):
        self.assertEqual(len(set(UNDERFILL_REASONS)), len(UNDERFILL_REASONS))
        for reason in ("memory", "rows", "prefetch_pending", "queue_empty"):
            self.assertIn(reason, UNDERFILL_REASONS)


if __name__ == "__main__":
    unittest.main()
