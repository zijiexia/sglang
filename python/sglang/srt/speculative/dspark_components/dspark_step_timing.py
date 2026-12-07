"""Opt-in timing of one DSpark decode step: host wall-clock between named marks, and
the device timeline between a few CUDA events.

SGLANG_DSPARK_STEP_TIMING_EVERY=N logs the medians every N decode steps; 0 (default)
leaves every call a single attribute test. Marks from the graph runners and the verify
executor land in the step the worker opened, so nothing is passed around.

The device events are read at a later step's start, once the step's last event has
completed (a non-blocking query): with the overlap scheduler the host runs ahead of the
device, so a step's events are usually still pending when the next step opens.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Device-timeline segments, as (name, start event, end event).
_DEVICE_SEGMENTS = (
    ("draft", "draft_begin", "draft_end"),
    ("draft_to_target", "draft_end", "target_begin"),
    ("target", "target_begin", "target_end"),
    ("target_tail", "target_end", "step_end"),
)


def _median(values: list) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _p90(values: list) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, (len(ordered) * 9) // 10)]


class DSparkStepTimer:
    def __init__(self) -> None:
        self.every = 0
        self.active = False
        self._configured = False
        self._host: dict[str, list] = {}
        self._device: dict[str, list] = {}
        self._order: list[str] = []
        self._last = 0
        self._begin = 0
        self._prev_begin = 0
        self._prev_end = 0
        self._events: dict[str, torch.cuda.Event] = {}
        # Steps whose events the device has not passed yet, oldest first.
        self._pending: deque[dict[str, torch.cuda.Event]] = deque(maxlen=64)
        self._prev_step_end: Optional[torch.cuda.Event] = None
        self._steps = 0
        # Host clock of the last between-steps mark (see gap_mark).
        self._gap_last = 0

    def _add(self, table: dict, name: str, value: float) -> None:
        samples = table.get(name)
        if samples is None:
            samples = table[name] = []
            if table is self._host:
                self._order.append(name)
        samples.append(value)

    def begin(self) -> None:
        """Open a decode step (the worker, once per non-idle decode forward)."""
        if not self._configured:
            self._configured = True
            self.every = max(0, int(envs.SGLANG_DSPARK_STEP_TIMING_EVERY.get()))
            if self.every:
                logger.info(
                    "DSpark step timing on: medians every %d decode steps.", self.every
                )
        if not self.every:
            return
        now = time.perf_counter_ns()
        self._collect_device()
        if self._prev_begin:
            self._add(self._host, "period", (now - self._prev_begin) / 1e3)
            self._add(self._host, "between_steps", (now - self._prev_end) / 1e3)
            self._add(self._host, "gap_run_pre", (now - self._gap_last) / 1e3)
        self._prev_begin = self._begin = self._last = now
        self._events = {}
        self.active = True

    def mark(self, name: str) -> None:
        """Host time since the previous mark, filed under ``name``."""
        if not self.active:
            return
        now = time.perf_counter_ns()
        self._add(self._host, name, (now - self._last) / 1e3)
        self._last = now

    def gap_mark(self, name: str) -> None:
        """Host time since the previous between-steps mark (or the step's end), filed
        under ``name``. Only between steps: the parts of ``between_steps``."""
        if not self.every or self.active or not self._prev_end:
            return
        now = time.perf_counter_ns()
        self._add(self._host, name, (now - self._gap_last) / 1e3)
        self._gap_last = now

    def device_mark(self, name: str) -> None:
        """A timing event at this point of the current stream."""
        if not self.active:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self._events[name] = event
        # Recording is host work too: keep it out of the neighbouring segments.
        self._last = time.perf_counter_ns()

    def timed_wait(self, name: str, wait) -> None:
        """Run ``wait()`` (a blocking sync outside the step, such as the scheduler's
        wait for the result copy) and file its host time under ``name``."""
        if not self.every:
            wait()
            return
        start = time.perf_counter_ns()
        wait()
        self._add(self._host, name, (time.perf_counter_ns() - start) / 1e3)

    def end(self) -> None:
        if not self.active:
            return
        self.device_mark("step_end")
        now = time.perf_counter_ns()
        self._add(self._host, "host_step", (now - self._begin) / 1e3)
        # Steps the host is ahead of the device when this one's launches are queued.
        self._add(self._host, "steps_ahead", float(len(self._pending)))
        self._prev_end = self._gap_last = now
        self._pending.append(self._events)
        self.active = False
        self._steps += 1
        if self._steps % self.every == 0:
            self._report()

    def _collect_device(self) -> None:
        while self._pending and self._pending[0]["step_end"].query():
            events = self._pending.popleft()
            if self._prev_step_end is not None and "draft_begin" in events:
                self._add(
                    self._device,
                    "step_end_to_draft",
                    self._prev_step_end.elapsed_time(events["draft_begin"]) * 1e3,
                )
            for name, start, stop in _DEVICE_SEGMENTS:
                if start in events and stop in events:
                    self._add(
                        self._device,
                        name,
                        events[start].elapsed_time(events[stop]) * 1e3,
                    )
            self._prev_step_end = events["step_end"]

    def _report(self) -> None:
        def fmt(table: dict, names) -> str:
            return " ".join(
                f"{name}={_median(table[name]):.0f}/{_p90(table[name]):.0f}"
                for name in names
                if table.get(name)
            )

        tail = ("host_step", "between_steps", "result_wait", "period", "steps_ahead")
        segments = [name for name in self._order if name not in tail]
        logger.info(
            "DSpark step timing, %d steps, p50/p90 us | host: %s | %s | device: %s",
            self.every,
            fmt(self._host, segments),
            fmt(self._host, tail),
            fmt(
                self._device,
                ["step_end_to_draft"] + [name for name, _, _ in _DEVICE_SEGMENTS],
            ),
        )
        self._host.clear()
        self._device.clear()
        self._order.clear()


STEP_TIMER = DSparkStepTimer()
