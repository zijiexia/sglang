"""Single-GPU sweep of the low-batch FC2's K tile and stage count (SM100 only).

No server: binds the low-batch routed MoE to random weights at one
intermediate width and, per (K tile, stages) pair, reports

* the FC2 and FC1 kernel times (torch profiler, median us),
* the time from FC1's end to FC2's end and from the front's start to FC2's
  end,
* the match against the stock FlashInfer TRT-LLM-gen path (lowest per-row
  cosine) and whether a token's output is bitwise the same alone and in the
  batch,

next to the stock path's own FC1 and FC2 kernels at the same rows. A pair the
kernel cannot be built for is reported as such and skipped.

Reading the numbers: the calls here are eager, so each kernel has finished
before the next is launched and a kernel's duration is its own work; the two
intervals are then mostly host launch time. In a server the chain replays
from a CUDA graph with programmatic dependent launch: FC2 starts before FC1
ends and its duration includes that wait, so there compare the interval from
FC1's end to FC2's end, not the durations.

    python3 test/manual/minimax_m3/bench_low_batch_fc2.py \
        --columns 384 --rows 8 16 --configs 128x8 192x4 192x6 384x2 384x3

The pair in ``runner.FC2_CTA_K`` / ``runner.FC2_STAGES`` is always included
and marked ``*``.
"""

import argparse
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_low_batch_moe import _finalize, _Layer  # noqa: E402

from sglang.srt.models.minimax_common.nvidia.low_batch_moe import (  # noqa: E402
    runner,
)

F = torch.nn.functional


def _kernel_times(fn, iters: int) -> dict:
    """Per kernel name: the (start, end) times (us) of its launches over
    ``iters`` calls of ``fn``, in launch order."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    kernels = sorted(
        (e for e in prof.events() if e.device_type == DeviceType.CUDA),
        key=lambda e: e.time_range.start,
    )
    times: dict = {}
    for e in kernels:
        times.setdefault(e.name, []).append((e.time_range.start, e.time_range.end))
    return times


def _spans(times: dict, key: str) -> list:
    found = [v for name, v in times.items() if key in name]
    return found[0] if found else []


def _duration(spans: list) -> float:
    return statistics.median(e - s for s, e in spans) if spans else float("nan")


def _between(first: list, last: list, edge: int) -> float:
    """Median time from ``first``'s start (``edge`` 0) or end (1) to
    ``last``'s end, launch by launch. With programmatic dependent launch a
    kernel's own duration includes its wait for the previous kernel, so
    kernels compare by these intervals, not by their durations."""
    if not first or len(first) != len(last):
        return float("nan")
    return statistics.median(b[1] - a[edge] for a, b in zip(first, last))


def _stock_row(layer: _Layer, rows: int, iters: int) -> str:
    x, logits = layer.inputs(rows)
    ids, weights = layer.routing(logits)

    def call():
        layer.stock(x, ids, weights)

    times = _kernel_times(call, iters)
    gemms = [v for name, v in times.items() if name.startswith("bmm_")]
    if len(gemms) == 2:
        fc1, fc2 = gemms
    elif len(gemms) == 1 and len(gemms[0]) % 2 == 0:
        # FC1 and FC2 under one kernel name: they alternate in launch order.
        fc1, fc2 = gemms[0][0::2], gemms[0][1::2]
    else:
        fc1 = fc2 = []
    quant = _spans(times, "QuantizePerToken")
    names = " | ".join(n[:60] for n in times if n.startswith("bmm_"))
    return (
        f"  stock          FC2 {_duration(fc2):6.2f}  FC1 {_duration(fc1):6.2f}"
        f"  FC1 end->FC2 end {_between(fc1, fc2, 1):6.2f}"
        f"  input quant start->FC2 end {_between(quant, fc2, 0):6.2f}\n"
        f"                 {names}"
    )


def _config_row(columns: int, rows: int, cta_k: int, stages: int, iters: int) -> str:
    current = (runner.FC2_CTA_K[columns], runner.FC2_STAGES[columns]) == (
        cta_k,
        stages,
    )
    label = f"{'*' if current else ' '} K {cta_k:3d} x {stages} st"
    saved = runner.FC2_CTA_K[columns], runner.FC2_STAGES[columns]
    runner.FC2_CTA_K[columns], runner.FC2_STAGES[columns] = cta_k, stages
    runner._fc2.cache_clear()
    try:
        try:
            layer = _Layer(columns)
        except Exception as error:  # a pair the kernel is not built for
            return f"{label}  not built: {type(error).__name__}: {str(error)[:60]}"
        x, logits = layer.inputs(rows)

        def call():
            layer.moe.run(x, logits)

        got = _finalize(*layer.moe.run(x, logits))
        ref = layer.stock(x, *layer.routing(logits))
        one = _finalize(*layer.moe.run(x[:1].contiguous(), logits[:1]))
        torch.cuda.synchronize()
        cos = float(F.cosine_similarity(got, ref, dim=1).min())
        bitwise = bool(torch.equal(got[:1], one))
        times = _kernel_times(call, iters)
        front, fc1, fc2 = (
            _spans(times, key) for key in ("LowBatchFront", "RoutedFc1", "RoutedFc2")
        )
        return (
            f"{label}  FC2 {_duration(fc2):6.2f}  FC1 {_duration(fc1):6.2f}"
            f"  FC1 end->FC2 end {_between(fc1, fc2, 1):6.2f}"
            f"  front start->FC2 end {_between(front, fc2, 0):6.2f}"
            f"  min cos {cos:.6f}  bitwise {'yes' if bitwise else 'NO'}"
        )
    finally:
        runner.FC2_CTA_K[columns], runner.FC2_STAGES[columns] = saved
        runner._fc2.cache_clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--columns", type=int, default=384)
    parser.add_argument("--rows", type=int, nargs="+", default=[8, 16])
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["128x8", "192x4", "192x6", "384x2", "384x3"],
        help="<K tile>x<stages> pairs",
    )
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    columns = args.columns
    configs = [tuple(map(int, c.split("x"))) for c in args.configs]
    current = runner.FC2_CTA_K[columns], runner.FC2_STAGES[columns]
    if current not in configs:
        configs.insert(0, current)
    print(f"{columns} intermediate columns, times in us (median of {args.iters})")
    for rows in args.rows:
        for repeat in range(args.repeats):
            print(f"rows {rows}, repeat {repeat}")
            print(_stock_row(_Layer(columns), rows, args.iters))
            for cta_k, stages in configs:
                print("  " + _config_row(columns, rows, cta_k, stages, args.iters))


if __name__ == "__main__":
    main()
