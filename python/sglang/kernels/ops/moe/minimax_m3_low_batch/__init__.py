# SPDX-License-Identifier: Apache-2.0
"""Low-batch (1-32 rows) routed MoE of MiniMax-M3.1 on SM100, in CuTe DSL.

Three launches for the routed experts of one layer, at 768 or 384
intermediate columns per rank (TP4 or TP8):

* ``front_cute.LowBatchFront``: top-4 routing, per-token NVFP4 of the input
  and the routing record;
* ``gemm_cute.RoutedFc1``: FC1 with SwiGLU-OAI; quantizes ``h`` per token tile;
* ``gemm_cute.RoutedFc2``: FC2, unweighted rows in permuted order.

``runner.LowBatchRoutedMoe`` binds them to one layer's weights and returns the
``(gemm2_out, expert_weights, expanded_idx_to_permuted_idx)`` triple of a
deferred finalize.

Nothing is imported here: the submodules need ``cutlass`` and compile kernels
for the current device, so callers import ``runner`` on first use.
"""
