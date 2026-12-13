"""--stream-hold-first-chunk: the first streamed chunk waits for stream_interval
tokens instead of going out with the first token."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import RequestOutputStats
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.output_streamer import (
    OutputSink,
    _GenerationStreamAccumulator,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import enter_scope, published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_REQUEST_STATS = RequestOutputStats(
    prompt_tokens=0,
    cached_tokens=0,
    cached_tokens_details=None,
    retraction_count=0,
    image_tokens=0,
    audio_tokens=0,
    video_tokens=0,
    time_stats=None,
)


class _StreamReq(FakeReq):
    def __init__(self, rid, stream_interval=None):
        self.rid = rid
        self.http_worker_ipc = None
        self._finished = False
        self.finished_reason = None
        self.finished_output = False
        self.finished_len = None
        self.beam_group = None
        self.stream = True
        self.sampling_params = SimpleNamespace(
            stream_interval=stream_interval,
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=False,
        )
        self.output_ids = []
        self.send_token_offset = 0
        self.send_output_token_logprobs_offset = 0
        self.detokenize_header_sent = False
        self.origin_input_ids = []
        self.origin_input_ids_unpadded = array("q")
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.cached_tokens_device = 0
        self.cached_tokens_host = 0
        self.cached_tokens_storage = 0
        self.retraction_count = 0
        self.request_stats_retraction_count = None
        self.time_stats = None
        self.return_hidden_states = False
        self.return_routed_experts = False
        self.return_indexer_topk = False
        self.return_sampling_mask = False
        self.sampling_mask_rows = None
        self.mm_image_tokens = 0
        self.mm_audio_tokens = 0
        self.mm_video_tokens = 0
        self.multimodal_inputs = None
        self.customized_info = None
        self.weight_version_events = []
        self.prefill_weight_versions = None

    @property
    def output_ids_through_stop(self):
        return self.output_ids

    def finish(self):
        self._finished = True
        self.finished_reason = SimpleNamespace(to_json=lambda: {"type": "length"})

    def finished(self):
        return self._finished

    take_request_stats_due = Req.take_request_stats_due
    take_detokenize_header_due = Req.take_detokenize_header_due

    def get_mm_token_counts(self):
        return 0, 0, 0

    def check_match_stop_str_prefix(self):
        return False


def _accept(req, *, stream_interval, hold_first_chunk):
    """One scheduler step's stream_output for `req`; the chunk size it sent."""
    acc = _GenerationStreamAccumulator(
        return_logprob=False,
        return_hidden_states=False,
        return_routed_experts=False,
        return_indexer_topk=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.DECODE,
        default_stream_interval=stream_interval,
        default_force_stream_interval=1,
        hold_first_chunk=hold_first_chunk,
        build_request_stats=lambda req: _REQUEST_STATS,
        is_request_level_customized_info_key=lambda key: False,
        current_weight_version="default",
        output_sink=OutputSink.DETOKENIZER,
    )
    acc.accept(req=req)
    return len(acc.output_ids_flat) if acc.rids else None


def _chunks(num_tokens, *, stream_interval, hold_first_chunk, tokens_per_step=1):
    """Stream a request that generates `num_tokens`, `tokens_per_step` a step.

    The first step carries one token, as the token prefill samples does when
    a PD decode server admits the request.
    """
    req = _StreamReq("r")
    chunks = []
    step = 1
    while len(req.output_ids) < num_tokens:
        n = min(step, num_tokens - len(req.output_ids))
        req.output_ids.extend(range(len(req.output_ids), len(req.output_ids) + n))
        if len(req.output_ids) == num_tokens:
            req.finish()
        sent = _accept(
            req, stream_interval=stream_interval, hold_first_chunk=hold_first_chunk
        )
        if sent is not None:
            chunks.append(sent)
        step = tokens_per_step
    return chunks


class TestStreamHoldFirstChunk(unittest.TestCase):
    def setUp(self):
        serving = patch(
            "sglang.srt.managers.scheduler_components.output_streamer.get_serving",
            return_value=SimpleNamespace(
                stream_interval=1,
                stream_hold_first_chunk=False,
                weight_version="default",
            ),
        )
        serving.start()
        self.addCleanup(serving.stop)
        enter_scope(self, published_topology(ranks={"dp_rank": 0}))

    def test_short_output_is_one_chunk(self):
        self.assertEqual(_chunks(15, stream_interval=20, hold_first_chunk=True), [15])

    def test_every_chunk_carries_the_interval(self):
        self.assertEqual(
            _chunks(100, stream_interval=20, hold_first_chunk=True), [20] * 5
        )

    def test_remainder_goes_out_at_finish(self):
        self.assertEqual(
            _chunks(45, stream_interval=20, hold_first_chunk=True), [20, 20, 5]
        )

    def test_multi_token_steps_hold_until_the_interval_is_passed(self):
        # One prefill token, then 3-token speculative steps: 1, 4, ..., 22.
        self.assertEqual(
            _chunks(40, stream_interval=20, hold_first_chunk=True, tokens_per_step=3),
            [22, 18],
        )

    def test_abort_flushes_the_held_tokens(self):
        req = _StreamReq("r")
        req.output_ids.extend(range(7))
        self.assertIsNone(_accept(req, stream_interval=20, hold_first_chunk=True))
        req.finish()
        self.assertEqual(_accept(req, stream_interval=20, hold_first_chunk=True), 7)

    def test_per_request_interval_overrides_the_server_default(self):
        req = _StreamReq("r", stream_interval=4)
        sent = []
        for i in range(8):
            req.output_ids.append(i)
            sent.append(_accept(req, stream_interval=20, hold_first_chunk=True))
        self.assertEqual(sent, [None, None, None, 4, None, None, None, 4])

    def test_default_sends_the_first_token_at_once(self):
        self.assertEqual(
            _chunks(45, stream_interval=20, hold_first_chunk=False),
            [1, 20, 20, 4],
        )

    def test_interval_one_is_unchanged(self):
        self.assertEqual(
            _chunks(3, stream_interval=1, hold_first_chunk=True), [1, 1, 1]
        )


if __name__ == "__main__":
    unittest.main()
