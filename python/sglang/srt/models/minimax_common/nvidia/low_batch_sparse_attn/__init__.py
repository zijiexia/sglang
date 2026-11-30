# SPDX-License-Identifier: Apache-2.0
"""Low-batch (1-32 rows) sparse decode attention of MiniMax-M3.1-Flash on SM100,
for a rank of 16 query heads (TP4) or 8 (TP8).

After the stock QKV projection and KV store, two PDL-chained CuTe DSL launches
a layer replace the MSA-v1 decode indexer GEMM, its top-k kernel and the Q8KV4
FMHA: ``index_cute.IndexScores`` scores every history page, and
``attend_cute.SparseAttention`` ranks each row's pages inside its own CTAs,
attends them and writes o_proj's MXFP8 input. ``index_cute.PageList`` runs once
a step ahead of them. The kernels follow vLLM's MiniMax-M3 ``specialized_decode``
attention (vllm-project/vllm, Apache-2.0, Copyright contributors to the vLLM
project), adapted to SGLang's NVFP4 page rows.

``layer`` binds them to the NVFP4 sparse backend. Import is deferred to first
use: the kernel modules pull in ``cutlass`` and compile for the current device.
"""
