import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.managers.scheduler import Scheduler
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


class TestRecordPrefillPass(CustomTestCase):
    def _record(self, fill, adder, *, enable_metrics=True):
        scheduler = SimpleNamespace(metrics_collector=MagicMock())
        with patch(
            "sglang.srt.managers.scheduler.get_observability",
            return_value=SimpleNamespace(enable_metrics=enable_metrics),
        ):
            Scheduler._record_prefill_pass(scheduler, fill, adder)
        return scheduler.metrics_collector

    def _adder(self, new_tokens):
        # The real class, so a renamed counter fails here and not on a server.
        adder = PrefillAdder.__new__(PrefillAdder)
        adder.log_input_tokens = new_tokens
        return adder

    def test_pass_reports_the_logged_new_tokens_and_its_reason(self):
        fill = PrefillPassFill(8192)
        fill.stopped("memory")
        metrics = self._record(fill, self._adder(4096))
        metrics.observe_prefill_pass.assert_called_once_with(4096, "memory")
        metrics.increment_prefill_pass_empty.assert_not_called()

    def test_full_pass_reports_no_reason(self):
        metrics = self._record(PrefillPassFill(8192), self._adder(8192))
        metrics.observe_prefill_pass.assert_called_once_with(8192, None)

    def test_empty_pass_counts_its_reason(self):
        fill = PrefillPassFill(8192)
        fill.skipped("prefetch_pending")
        metrics = self._record(fill, None)
        metrics.increment_prefill_pass_empty.assert_called_once_with("prefetch_pending")
        metrics.observe_prefill_pass.assert_not_called()

    def test_nothing_is_recorded_with_metrics_off(self):
        metrics = self._record(PrefillPassFill(8192), None, enable_metrics=False)
        self.assertEqual(metrics.mock_calls, [])

    def test_adder_keeps_the_counter_the_recorder_reads(self):
        import inspect

        self.assertIn("self.log_input_tokens", inspect.getsource(PrefillAdder.__init__))


if __name__ == "__main__":
    unittest.main()
