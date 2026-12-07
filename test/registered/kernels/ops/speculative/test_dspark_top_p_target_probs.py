"""DSpark accept target distribution with top-p and no top-k: the tie-preserving row
softmax (SGLANG_DSPARK_TOP_P_FUSED_SOFTMAX) against torch's softmax, both followed
by the deterministic top-p renormalization, and the one-call chain
(SGLANG_DSPARK_TOP_P_ONE_CALL) against that renormalization on its own softmax."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import functools
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.speculative.dspark.softmax_ties import softmax_temp_keep_ties
from sglang.kernels.ops.speculative.dspark.top_p_probs import (
    compact_fell_back,
    top_p_mask_logits,
    top_p_probs,
    top_p_probs_softmax,
)
from sglang.srt.layers import sampling_renorm
from sglang.srt.speculative import dflash_utils
from sglang.test.test_utils import CustomTestCase

DEVICE = torch.device("cuda")
ROWS, VOCAB = 8, 200064
# Rows whose kept set may differ from the torch path. Measured on GB300: 51 of 480
# (near-uniform rows 46/96, FP32 random LM-like 5/96, BF16-valued, tied and one-hot 0).
MAX_DIFFERING_ROW_FRACTION = 0.15


def _logits(kind: str, seed: int) -> torch.Tensor:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    if kind == "lm":  # a few large values over a broad tail
        x = torch.randn(ROWS, VOCAB, device=DEVICE, generator=g) * 2.0
        top = torch.randint(0, VOCAB, (ROWS, 64), device=DEVICE, generator=g)
        x.scatter_add_(1, top, torch.rand(ROWS, 64, device=DEVICE, generator=g) * 14.0)
    elif kind == "one_hot":  # one token holds almost all the mass
        x = torch.randn(ROWS, VOCAB, device=DEVICE, generator=g)
        hot = torch.randint(0, VOCAB, (ROWS, 1), device=DEVICE, generator=g)
        x.scatter_(1, hot, 40.0)
    elif kind == "uniform":  # nearly flat
        x = torch.randn(ROWS, VOCAB, device=DEVICE, generator=g) * 1e-3
    elif kind == "ties":  # few distinct values, so whole groups sit at the threshold
        x = (
            torch.randint(0, 12, (ROWS, VOCAB), device=DEVICE, generator=g).float()
            * 0.5
        )
    elif kind == "lm_bf16":  # FP32 logits holding BF16 values: ties everywhere
        x = _logits("lm", seed).bfloat16().float()
    else:
        raise ValueError(kind)
    return x.contiguous()


def _target_probs(logits, top_p, temperature, *, fused=False, one_call=False):
    info = SimpleNamespace(
        temperatures=torch.full((1, 1), temperature, device=DEVICE),
        top_ps=torch.full((1,), top_p, device=DEVICE),
        top_ks=None,
        need_top_k_sampling=False,
        need_top_p_sampling=True,
    )
    return dflash_utils.build_speculative_verify_target_probs(
        next_token_logits=logits,
        sampling_info=info,
        draft_token_num=ROWS,
        bs=1,
        fused_softmax=fused,
        one_call_top_p=one_call,
    ).view(ROWS, VOCAB)


KINDS = ("lm", "lm_bf16", "one_hot", "uniform", "ties")


def _whole_tie_groups(logits_row, kept) -> bool:
    """The kept tokens are a union of whole groups of equal logits: the smallest kept
    logit is above the largest dropped one."""
    if bool(kept.all()) or not bool(kept.any()):
        return True
    return float(logits_row[kept].min()) > float(logits_row[~kept].max())


class TestTopPFusedSoftmax(CustomTestCase):
    def setUp(self):
        # More than one TP rank runs the deterministic renormalization.
        self._saved = dflash_utils.top_p_renorm_prob
        dflash_utils.top_p_renorm_prob = functools.partial(
            sampling_renorm._top_p_renorm_prob, deterministic=True
        )

    def tearDown(self):
        dflash_utils.top_p_renorm_prob = self._saved

    def _softmax(self, logits, temperature):
        return softmax_temp_keep_ties(
            logits=logits,
            temperatures=torch.full((1, 1), temperature, device=logits.device),
            rows_per_request=ROWS,
        )

    def test_softmax_matches_torch_and_keeps_ties(self):
        for kind in KINDS:
            for temperature in (0.7, 1.0, 1.3):
                logits = _logits(kind, 3)
                got = self._softmax(logits, temperature)
                want = torch.softmax(logits.double() / temperature, dim=-1)
                torch.testing.assert_close(got.double(), want, rtol=2e-6, atol=1e-12)
                # Equal logits, equal bits: within a row, as many distinct
                # probabilities as distinct logits (softmax is monotone), no more.
                for row in range(ROWS):
                    self.assertLessEqual(
                        got[row].unique().numel(), logits[row].unique().numel(), kind
                    )

    def test_softmax_is_bit_repeatable(self):
        """Every TP rank must form the same bits from the same logits."""
        for kind in KINDS:
            logits = _logits(kind, 3)
            runs = [self._softmax(logits, 0.8) for _ in range(4)]
            for other in runs[1:]:
                self.assertTrue(torch.equal(runs[0], other), kind)
            for index in range(1, torch.cuda.device_count()):
                there = self._softmax(logits.to(torch.device("cuda", index)), 0.8)
                self.assertTrue(torch.equal(runs[0].cpu(), there.cpu()), (kind, index))
            a = _target_probs(logits, 0.95, 0.8, fused=True)
            b = _target_probs(logits, 0.95, 0.8, fused=True)
            self.assertTrue(torch.equal(a, b), kind)

    def test_kept_set_is_whole_tie_groups_and_close_to_torch_path(self):
        """The cut never falls inside a group of tied tokens, on either path. The two
        kept sets may still differ where the normalizer's last bits move the cut from
        one group boundary to the next; that is counted and bounded."""
        rows = differing_rows = 0
        worst_prob_diff = 0.0
        per_kind = {}
        for kind in KINDS:
            kind_rows = kind_diff = 0
            for top_p in (0.5, 0.9, 0.95, 0.999):
                for temperature in (0.7, 1.0, 1.3):
                    logits = _logits(kind, 11)
                    ref = _target_probs(logits, top_p, temperature, fused=False)
                    new = _target_probs(logits, top_p, temperature, fused=True)
                    self.assertTrue(torch.isfinite(new).all())
                    torch.testing.assert_close(
                        new.sum(-1), torch.ones(ROWS, device=DEVICE), atol=1e-4, rtol=0
                    )
                    for row in range(ROWS):
                        kind_rows += 1
                        kept_ref, kept_new = ref[row] > 0, new[row] > 0
                        where = (kind, top_p, temperature, row)
                        self.assertTrue(_whole_tie_groups(logits[row], kept_new), where)
                        self.assertTrue(_whole_tie_groups(logits[row], kept_ref), where)
                        if bool((kept_ref ^ kept_new).any()):
                            kind_diff += 1
                        else:
                            worst_prob_diff = max(
                                worst_prob_diff,
                                float((ref[row] - new[row]).abs().max()),
                            )
            per_kind[kind] = f"{kind_diff}/{kind_rows}"
            rows += kind_rows
            differing_rows += kind_diff
        print(
            f"top-p kept set, tie-preserving vs torch softmax: rows that differ {per_kind}"
            f" (total {differing_rows}/{rows}); same-set rows: max |dp| {worst_prob_diff:.2e}"
        )
        self.assertLessEqual(differing_rows / rows, MAX_DIFFERING_ROW_FRACTION)
        self.assertLess(worst_prob_diff, 1e-5)

    def test_switch_off_is_the_torch_softmax_path(self):
        logits = _logits("lm", 5)
        ref = dflash_utils.top_p_renorm_prob(
            torch.softmax(logits / torch.full((ROWS, 1), 1.3, device=DEVICE), dim=-1),
            torch.full((ROWS,), 0.9, device=DEVICE),
        )
        self.assertTrue(torch.equal(_target_probs(logits, 0.9, 1.3, fused=False), ref))


class TestTopPOneCall(TestTopPFusedSoftmax):
    """The one-call chain. Its softmax passes the tie-preserving softmax's tests; its
    kept set is exactly what the deterministic renormalization keeps on that softmax."""

    def _softmax(self, logits, temperature):
        return top_p_probs_softmax(
            logits=logits,
            temperatures=torch.full((1, 1), temperature, device=logits.device),
            rows_per_request=ROWS,
        )

    def test_softmax_is_bit_repeatable(self):
        super().test_softmax_is_bit_repeatable()
        for kind in KINDS:
            logits = _logits(kind, 3)
            runs = [_target_probs(logits, 0.95, 0.8, one_call=True) for _ in range(4)]
            for other in runs[1:]:
                self.assertTrue(torch.equal(runs[0], other), kind)
            for index in range(1, torch.cuda.device_count()):
                there = dflash_utils.build_speculative_verify_target_probs(
                    next_token_logits=logits.to(torch.device("cuda", index)),
                    sampling_info=SimpleNamespace(
                        temperatures=torch.full((1, 1), 0.8, device=f"cuda:{index}"),
                        top_ps=torch.full((1,), 0.95, device=f"cuda:{index}"),
                        need_top_k_sampling=False,
                        need_top_p_sampling=True,
                    ),
                    draft_token_num=ROWS,
                    bs=1,
                    one_call_top_p=True,
                ).view(ROWS, VOCAB)
                self.assertTrue(torch.equal(runs[0].cpu(), there.cpu()), (kind, index))

    def test_kept_set_is_the_renorm_of_its_softmax(self):
        worst = 0.0
        for kind in KINDS:
            for top_p in (0.5, 0.9, 0.95, 0.999, 1.0):
                for temperature in (0.7, 1.0, 1.3):
                    logits = _logits(kind, 11)
                    ref = dflash_utils.top_p_renorm_prob(
                        self._softmax(logits, temperature),
                        torch.full((ROWS,), top_p, device=DEVICE),
                    )
                    new = _target_probs(logits, top_p, temperature, one_call=True)
                    where = (kind, top_p, temperature)
                    self.assertTrue(torch.equal(ref > 0, new > 0), where)
                    for row in range(ROWS):
                        self.assertTrue(
                            _whole_tie_groups(logits[row], new[row] > 0), where
                        )
                        # Tied tokens that are kept stay tied after the rescale.
                        self.assertLessEqual(
                            new[row].unique().numel(),
                            logits[row].unique().numel() + 1,
                            where,
                        )
                    # The kept mass is added in another order: last bits only.
                    torch.testing.assert_close(new, ref, rtol=2e-6, atol=0)
                    worst = max(worst, float((new - ref).abs().max()))
        print(f"one-call top-p vs renorm of its softmax: max |dp| {worst:.2e}")

    def test_requests_take_their_own_temperature_and_top_p(self):
        logits = _logits("lm_bf16", 7)
        temperatures = torch.tensor([[0.7], [1.3]], device=DEVICE)
        top_ps = torch.tensor([0.9, 0.5], device=DEVICE)
        info = SimpleNamespace(
            temperatures=temperatures,
            top_ps=top_ps,
            need_top_k_sampling=False,
            need_top_p_sampling=True,
        )
        got = dflash_utils.build_speculative_verify_target_probs(
            next_token_logits=logits,
            sampling_info=info,
            draft_token_num=ROWS // 2,
            bs=2,
            one_call_top_p=True,
        ).view(ROWS, VOCAB)
        half = ROWS // 2
        for request in range(2):
            rows = slice(request * half, (request + 1) * half)
            want = _target_probs(
                torch.cat([logits[rows]] * 2),
                float(top_ps[request]),
                float(temperatures[request]),
                one_call=True,
            )[:half]
            self.assertTrue(torch.equal(got[rows], want), request)

    def test_masked_logits_keep_the_same_tokens(self):
        for kind in KINDS:
            logits = _logits(kind, 13)
            probs = _target_probs(logits, 0.9, 1.3, one_call=True)
            args = dict(
                temperatures=torch.full((1, 1), 1.3, device=DEVICE),
                top_ps=torch.full((1,), 0.9, device=DEVICE),
                rows_per_request=ROWS,
            )
            thresholds = torch.empty(ROWS, device=DEVICE)
            masked = top_p_mask_logits(
                logits=logits, logit_thresholds=thresholds, **args
            )
            kept = probs > 0
            # The per-row logit threshold reproduces the kept set on the raw logits.
            self.assertTrue(torch.equal(logits >= thresholds[:, None], kept), kind)
            from_probs = torch.empty(ROWS, device=DEVICE)
            again = top_p_probs(logits=logits, logit_thresholds=from_probs, **args)
            self.assertTrue(torch.equal(again, probs), kind)
            self.assertTrue(torch.equal(from_probs, thresholds), kind)
            self.assertTrue(torch.equal(masked[kept], logits[kept]), kind)
            self.assertTrue(bool(torch.isneginf(masked[~kept]).all()), kind)
            in_place = logits.clone()
            top_p_mask_logits(logits=in_place, out=in_place, **args)
            self.assertTrue(torch.equal(in_place, masked), kind)

    def test_other_logits_fall_back(self):
        logits = _logits("lm", 5)
        ref = _target_probs(logits.bfloat16(), 0.9, 1.3)
        got = _target_probs(logits.bfloat16(), 0.9, 1.3, one_call=True)
        self.assertTrue(torch.equal(got, ref))

    # Inherited comparisons against the torch-softmax path belong to the parent.
    test_kept_set_is_whole_tie_groups_and_close_to_torch_path = None
    test_switch_off_is_the_torch_softmax_path = None


def _peaked(rows: int, seed: int) -> torch.Tensor:
    """BF16-valued LM-like rows, as a verify step's target logits are."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(rows, VOCAB, device=DEVICE, generator=g)
    top = torch.randint(0, VOCAB, (rows, 64), device=DEVICE, generator=g)
    boost = 8.0 + torch.rand(rows, 64, device=DEVICE, generator=g) * 12.0
    x.scatter_add_(1, top, boost)
    return x.bfloat16().float().contiguous()


class TestTopPOneCallCompact(CustomTestCase):
    """SGLANG_DSPARK_TOP_P_ONE_CALL_COMPACT: the threshold search on the tokens that can
    be kept gives the probabilities of the search on the full rows."""

    def _both(self, logits, top_ps, temperatures, rows_per_request):
        args = dict(
            logits=logits,
            temperatures=temperatures,
            top_ps=top_ps,
            rows_per_request=rows_per_request,
        )
        return top_p_probs(compact=False, **args), top_p_probs(compact=True, **args)

    def test_same_probabilities_as_the_full_search(self):
        # "uniform" has more candidates per slice than the buffer holds: the call takes
        # the full rows. top_p 0.9999 and 1.0 are above the compact range.
        for kind in KINDS:
            for top_p in (0.5, 0.9, 0.95, 0.999, 0.9999, 1.0):
                for temperature in (0.7, 1.0, 1.3):
                    logits = _logits(kind, 17)
                    full, compact = self._both(
                        logits,
                        torch.full((1,), top_p, device=DEVICE),
                        torch.full((1, 1), temperature, device=DEVICE),
                        ROWS,
                    )
                    where = (kind, top_p, temperature)
                    self.assertTrue(torch.equal(full, compact), where)
                    fell_back = bool(compact_fell_back(logits).any())
                    if top_p > 0.9995 or kind == "uniform":
                        self.assertTrue(fell_back, where)
                    if kind == "one_hot" and top_p <= 0.999:
                        self.assertFalse(fell_back, where)

    def test_verify_sized_batches(self):
        # 12 and 16 requests of 8 rows. Peaked rows at temperature 1 stay within the
        # buffer; a hot, wide request (many tokens above the floor) sends the call to
        # the full rows. Same probabilities either way.
        for requests in (1, 12, 16, 24):
            rows = requests * 8
            logits = _peaked(rows, 100 + requests)
            g = torch.Generator(device=DEVICE).manual_seed(requests)
            top_ps = 0.5 + 0.45 * torch.rand(requests, device=DEVICE, generator=g)
            full, compact = self._both(
                logits, top_ps, torch.ones(requests, 1, device=DEVICE), 8
            )
            self.assertTrue(torch.equal(full, compact), requests)
            self.assertFalse(bool(compact_fell_back(logits).any()), requests)
            kept = (compact > 0).sum(dim=-1)
            self.assertGreater(int(kept.min()), 0)
            self.assertLess(int(kept.max()), 512)

            temperatures = 0.6 + torch.rand(requests, 1, device=DEVICE, generator=g)
            top_ps = 0.5 + 0.49 * torch.rand(requests, device=DEVICE, generator=g)
            full, compact = self._both(logits, top_ps, temperatures, 8)
            self.assertTrue(torch.equal(full, compact), requests)

    def test_one_flat_row_sends_the_call_to_the_full_rows(self):
        logits = _peaked(16, 5)
        logits[3] = _logits("uniform", 5)[0]
        logits[11] = _logits("ties", 5)[0]
        full, compact = self._both(
            logits,
            torch.full((2,), 0.95, device=DEVICE),
            torch.ones(2, 1, device=DEVICE),
            8,
        )
        self.assertTrue(torch.equal(full, compact))
        flags = compact_fell_back(logits)
        self.assertTrue(bool(flags[3]) and not bool(flags[0]))

    def test_many_candidates_in_one_slice(self):
        # 600 tokens of one 4096-token slice share most of the mass: over the per-slice
        # capacity, so the call must fall back, not drop candidates.
        logits = torch.full((8, VOCAB), -30.0, device=DEVICE)
        logits[:, 5000:5600] = 0.0
        logits[:, 100000] = 3.0
        full, compact = self._both(
            logits,
            torch.full((1,), 0.95, device=DEVICE),
            torch.ones(1, 1, device=DEVICE),
            8,
        )
        self.assertTrue(torch.equal(full, compact))
        self.assertTrue(bool(compact_fell_back(logits).all()))
        self.assertGreater(int((compact[0] > 0).sum()), 512)

    def test_bit_repeatable_and_masked_logits(self):
        logits = _peaked(96, 9)
        args = dict(
            logits=logits,
            temperatures=torch.ones(12, 1, device=DEVICE),
            top_ps=torch.full((12,), 0.95, device=DEVICE),
            rows_per_request=8,
        )
        runs = [top_p_probs(compact=True, **args) for _ in range(4)]
        for other in runs[1:]:
            self.assertTrue(torch.equal(runs[0], other))
        thresholds = torch.empty(96, device=DEVICE)
        masked = top_p_mask_logits(compact=True, logit_thresholds=thresholds, **args)
        kept = runs[0] > 0
        self.assertTrue(torch.equal(logits >= thresholds[:, None], kept))
        self.assertTrue(torch.equal(masked[kept], logits[kept]))
        self.assertTrue(bool(torch.isneginf(masked[~kept]).all()))

    def test_plain_radix_keeps_the_same_tokens(self):
        """SGLANG_DSPARK_TOP_P_ONE_CALL_PLAIN_RADIX: float histograms add in no fixed
        order, so only a row whose kept mass is within rounding of top_p may move, and
        then by one group of tied tokens."""
        differing = rows_seen = 0
        for kind in KINDS:
            for top_p in (0.5, 0.9, 0.95, 0.999):
                logits = _logits(kind, 23)
                args = dict(
                    logits=logits,
                    temperatures=torch.ones(1, 1, device=DEVICE),
                    top_ps=torch.full((1,), top_p, device=DEVICE),
                    rows_per_request=ROWS,
                )
                want = top_p_probs(compact=False, plain_radix=False, **args)
                for compact in (False, True):
                    got = top_p_probs(compact=compact, plain_radix=True, **args)
                    for row in range(ROWS):
                        rows_seen += 1
                        kept, ref = got[row] > 0, want[row] > 0
                        self.assertTrue(_whole_tie_groups(logits[row], kept), kind)
                        if torch.equal(kept, ref):
                            torch.testing.assert_close(
                                got[row], want[row], rtol=2e-6, atol=0
                            )
                            continue
                        differing += 1
                        # One more or one fewer tie group: the kept masses straddle top_p.
                        soft = top_p_probs_softmax(
                            logits=logits,
                            temperatures=args["temperatures"],
                            rows_per_request=ROWS,
                        )[row].double()
                        smaller = min(float(soft[kept].sum()), float(soft[ref].sum()))
                        self.assertAlmostEqual(
                            smaller, top_p, delta=top_p * 1e-5, msg=(kind, top_p)
                        )
                        union = kept | ref
                        self.assertTrue(
                            bool(union.eq(kept).all() or union.eq(ref).all())
                        )
        print(
            f"plain radix: {differing} of {rows_seen} rows keep a different tie group"
        )
        self.assertLessEqual(differing, rows_seen * MAX_DIFFERING_ROW_FRACTION)

    def test_env_switch_is_the_default(self):
        from sglang.srt.environ import envs

        logits = _peaked(8, 21)
        args = dict(
            logits=logits,
            temperatures=torch.ones(1, 1, device=DEVICE),
            top_ps=torch.full((1,), 0.9, device=DEVICE),
            rows_per_request=8,
        )
        want = top_p_probs(compact=False, **args)
        with envs.SGLANG_DSPARK_TOP_P_ONE_CALL_COMPACT.override(True):
            self.assertTrue(torch.equal(top_p_probs(**args), want))


if __name__ == "__main__":
    unittest.main()
