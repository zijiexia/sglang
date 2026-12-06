"""Why a prefill admission pass ran below its token budget.

The admission loop reports the first reason it stopped and every candidate it
skipped; `reason()` turns that into one label per pass for the pass-fill metrics.
"""

from __future__ import annotations

from typing import Optional

# A pass at or above this share of its token budget counts as full: page
# rounding and tile alignment keep a full pass a little under the budget.
FULL_PASS_FRACTION = 0.975

UNDERFILL_REASONS = (
    # The first refused candidate did not fit the KV memory budget.
    "memory",
    # The batch has no request row left.
    "rows",
    # The adder stopped on a compute budget below the chunk budget.
    "budget_spent",
    # The continuing chunked request found no budget; no one is admitted.
    "chunk_parked",
    # The adder deferred the head candidate.
    "defer",
    # The bounded policy window closed.
    "policy_window",
    # Candidates were passed over while their store read was not usable yet.
    "prefetch_pending",
    # Linker load_mode "owned": candidates passed over while their read has
    # not landed; while the memory gate refuses their load; while the cap on
    # reads in flight holds them; while the pool drains towards an earlier
    # request; before load admission has looked them up.
    "loading",
    "load_gate",
    "load_cap",
    "drain",
    "lookup_pending",
    # Candidates were passed over while their staged data was not ready.
    "staging_pending",
    # Candidates were passed over for LoRA, pooling mode or a lost device hit.
    "other_skip",
    # Every waiting request was admitted and the pass is still not full.
    "queue_empty",
)


class PrefillPassFill:
    """Stop and skip reasons of one prefill admission pass."""

    __slots__ = ("budget", "stop", "skips")

    def __init__(self, budget: Optional[int]):
        self.budget = budget
        self.stop: Optional[str] = None
        self.skips: dict[str, int] = {}

    def stopped(self, reason: str) -> None:
        if self.stop is None:
            self.stop = reason

    def skipped(self, reason: str) -> None:
        self.skips[reason] = self.skips.get(reason, 0) + 1

    def is_full(self, new_tokens: int) -> bool:
        return bool(self.budget) and new_tokens >= FULL_PASS_FRACTION * self.budget

    def reason(self, new_tokens: int) -> Optional[str]:
        """The label of a pass that ran `new_tokens`; None when it is full or
        has no token budget."""
        if not self.budget or self.is_full(new_tokens):
            return None
        if self.stop is not None:
            return self.stop
        if self.skips:
            # The most frequent skip; ties go to the name, so every rank of an
            # attention group reports the same label.
            return max(sorted(self.skips), key=self.skips.__getitem__)
        return "queue_empty"
