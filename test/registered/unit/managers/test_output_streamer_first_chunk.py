"""When a streaming request's first chunk is sent under --stream-interval N > 1:
at once by default, or only once N tokens are ready with first_chunk_at_interval."""

from types import SimpleNamespace

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import RequestOutputStats
from sglang.srt.managers.scheduler_components.output_streamer import (
    OutputSink,
    _GenerationStreamAccumulator,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_STATS = RequestOutputStats(
    prompt_tokens=0,
    cached_tokens=0,
    cached_tokens_details=None,
    retraction_count=0,
    image_tokens=0,
    audio_tokens=0,
    video_tokens=0,
    time_stats=None,
)


class _StreamingReq(FakeReq):
    def __init__(self, output_ids, *, finished=False):
        from array import array

        self.rid = "req"
        self.http_worker_ipc = None
        self.finished_reason = None
        self.finished_output = False
        self.finished_len = None
        self.stream = True
        self.sampling_params = SimpleNamespace(
            max_new_tokens=1024,
            stream_interval=None,
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=False,
        )
        self.output_ids = list(output_ids)
        self.output_ids_through_stop = list(output_ids)
        self.send_token_offset = 0
        self.send_output_token_logprobs_offset = 0
        self.detokenize_header_sent = False
        self.origin_input_ids = []
        self.origin_input_ids_unpadded = array("q")
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.retraction_count = 0
        self.request_stats_retraction_count = None
        self.time_stats = SimpleNamespace(
            prefill_finished_time=0.0, enable_metrics=False
        )
        self.weight_version_events = []
        self.prefill_weight_versions = None
        self.mm_image_tokens = 0
        self.mm_audio_tokens = 0
        self.mm_video_tokens = 0
        self.multimodal_inputs = None
        self.customized_info = None
        self.is_retracted = False
        self.beam_group = None
        self.return_logprob = False
        self.input_logprob_sent = True
        self._finished = finished

    def finished(self):
        return self._finished

    def check_match_stop_str_prefix(self):
        return False

    from sglang.srt.managers.schedule_batch import Req as _Req

    take_request_stats_due = _Req.take_request_stats_due
    take_detokenize_header_due = _Req.take_detokenize_header_due

    def get_mm_token_counts(self):
        return 0, 0, 0


def _sent(output_ids, *, first_chunk_at_interval, interval=20, finished=False):
    acc = _GenerationStreamAccumulator(
        return_logprob=False,
        return_hidden_states=False,
        return_routed_experts=False,
        return_indexer_topk=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.NULL,
        default_stream_interval=interval,
        default_force_stream_interval=50,
        first_chunk_at_interval=first_chunk_at_interval,
        build_request_stats=lambda req: _STATS,
        output_sink=OutputSink.DETOKENIZER,
        is_request_level_customized_info_key=lambda key: False,
        current_weight_version=None,
    )
    acc.accept(req=_StreamingReq(output_ids, finished=finished))
    return acc.rids == ["req"]


def test_default_sends_the_first_tokens_at_once():
    assert _sent([1, 2, 3, 4], first_chunk_at_interval=False)


def test_first_chunk_waits_for_the_interval():
    assert not _sent([1, 2, 3, 4], first_chunk_at_interval=True)
    assert not _sent(list(range(19)), first_chunk_at_interval=True)
    assert _sent(list(range(20)), first_chunk_at_interval=True)
    assert _sent(list(range(23)), first_chunk_at_interval=True)


def test_a_finished_request_is_always_sent():
    assert _sent([1, 2], first_chunk_at_interval=True, finished=True)


def test_interval_one_is_unaffected():
    assert _sent([1], first_chunk_at_interval=True, interval=1)
