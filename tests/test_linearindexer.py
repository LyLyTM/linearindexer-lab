import random
import unittest
from fractions import Fraction as F

from linearindexer.core import (
    all_scores, amdahl, census, folded_query, gap, linear_score,
    make_instance, margin_certificate, needed_shortlist, negative_mass,
    original_score, recall_at_k, rerank_recall, scan_costs, topk_set,
)

W = [F(1), F(1)]
Q = [(F(1), F(0)), (F(0), F(1))]


class TestIdentityAndGap(unittest.TestCase):
    def test_folding_identity_exact(self):
        rng = random.Random(0)
        for _ in range(30):
            w, q, keys = make_instance(rng, 8, 32, 8)
            qs = folded_query(w, q)
            for key in keys:
                direct = sum((wi * sum((a * b for a, b in zip(qi, key)), F(0))
                              for wi, qi in zip(w, q)), F(0))
                self.assertEqual(direct, sum((a * b for a, b in zip(qs, key)), F(0)))
                self.assertEqual(direct, linear_score(w, q, key))

    def test_gap_formula_and_sign_positive_weights(self):
        rng = random.Random(1)
        for _ in range(30):
            w, q, keys = make_instance(rng, 6, 24, 6)
            for key in keys:
                self.assertGreaterEqual(gap(w, q, key), 0)
                self.assertLessEqual(gap(w, q, key), negative_mass(w, q, key))

    def test_gap_zero_when_all_dots_nonnegative(self):
        key = (F(3), F(4))
        self.assertEqual(gap(W, Q, key), 0)
        self.assertEqual(original_score(W, Q, key), linear_score(W, Q, key))

    def test_cancellation_counterexample(self):
        a, b = (F(10), F(-9)), (F(2), F(2))
        self.assertEqual((original_score(W, Q, a), linear_score(W, Q, a)), (F(10), F(1)))
        self.assertEqual((original_score(W, Q, b), linear_score(W, Q, b)), (F(4), F(4)))
        self.assertEqual(recall_at_k(W, Q, [a, b], 1), F(0))

    def test_signed_weights_gap_can_be_negative(self):
        w = [F(-1), F(1)]
        self.assertLess(gap(w, Q, (F(-5), F(0))), 0)

    def test_relu_after_sum_ranking_matches_linear_except_zero_ties(self):
        rng = random.Random(2)
        w, q, keys = make_instance(rng, 8, 64, 8)
        _, l, _ = all_scores(w, q, keys)
        relu_l = [max(x, F(0)) for x in l]
        # positive linear scores keep their exact order under ReLU-after-sum
        pos = [i for i in range(len(l)) if l[i] > 0]
        self.assertEqual(sorted(pos, key=lambda i: -l[i]),
                         sorted(pos, key=lambda i: -relu_l[i]))


class TestRecallCensus(unittest.TestCase):
    def test_coupled_recall_exact(self):
        c = census(60, H=8, N=64, d=8, k=8, mode="coupled", seed=1)
        self.assertEqual(c["mean_recall"], F(1))
        self.assertEqual(c["exact_rate"], F(1))
        self.assertEqual(c["neg_frac_topk"], F(0))
        self.assertEqual(c["mean_needed_m"], F(8))

    def test_anticorrelated_much_worse_than_independent(self):
        ind = census(80, H=8, N=64, d=8, k=8, mode="independent", seed=1)
        anti = census(80, H=8, N=64, d=8, k=8, mode="anticorrelated", seed=1)
        self.assertLess(anti["mean_recall"], ind["mean_recall"] - F(1, 5))
        self.assertEqual(anti["neg_frac_topk"], F(1, 2))

    def test_more_heads_lower_recall_independent(self):
        small = census(40, H=2, N=128, d=8, k=16, seed=2)
        big = census(40, H=64, N=128, d=8, k=16, seed=2)
        self.assertLess(big["mean_recall"], small["mean_recall"])

    def test_concentrated_weights_help(self):
        conc = census(80, H=8, N=64, d=8, k=8, weight_mode="concentrated", seed=3)
        uni = census(80, H=8, N=64, d=8, k=8, weight_mode="uniform", seed=3)
        self.assertGreater(conc["mean_recall"], uni["mean_recall"] + F(1, 10))

    def test_rerank_monotone_and_full_shortlist_exact(self):
        rng = random.Random(5)
        for _ in range(20):
            w, q, keys = make_instance(rng, 8, 64, 8)
            vals = [rerank_recall(w, q, keys, 8, m) for m in [8, 16, 32, 64]]
            self.assertEqual(vals, sorted(vals))
            self.assertEqual(vals[-1], F(1))
            self.assertGreaterEqual(vals[0], recall_at_k(w, q, keys, 8) - F(1))

    def test_needed_shortlist_is_minimal(self):
        rng = random.Random(6)
        for _ in range(20):
            w, q, keys = make_instance(rng, 8, 64, 8)
            m = needed_shortlist(w, q, keys, 8)
            self.assertEqual(rerank_recall(w, q, keys, 8, m), F(1))
            if m > 8:
                self.assertLess(rerank_recall(w, q, keys, 8, m - 1), F(1))

    def test_adversarial_fillers_push_needed_m_to_N(self):
        for nfill in [1, 4, 9, 99]:
            keys = [(F(10), F(-9))] + [(F(2), F(2))] * nfill
            self.assertEqual(recall_at_k(W, Q, keys, 1), F(0))
            self.assertEqual(needed_shortlist(W, Q, keys, 1), nfill + 1)


class TestCostAndCertificate(unittest.TestCase):
    def test_scan_speedup_near_H(self):
        c = scan_costs(64, 262144, 128)
        self.assertEqual(c["speedup"], F(262144, 4097))
        self.assertLess(c["speedup"], 64)
        self.assertGreater(c["speedup"], F(639, 10))

    def test_rerank_cost_formula(self):
        c = scan_costs(64, 262144, 128, m=4096)
        self.assertEqual(c["rerank"], c["linear"] + 4096 * 64 * 128)
        self.assertEqual(c["rerank_speedup"], F(262144, 8193))

    def test_amdahl_against_abstract_numbers(self):
        a = amdahl(F(333, 1000), F(104, 10))
        self.assertEqual(a, F(52000, 36349))
        self.assertGreater(a, F(139, 100))  # ideal Amdahl above reported 1.39x

    def test_margin_certificate_sufficient_not_necessary(self):
        rng = random.Random(11)
        cert = exact = 0
        for _ in range(30):
            w, q, keys = make_instance(rng, 8, 64, 8, "coupled")
            certified, _, _ = margin_certificate(w, q, keys, 8)
            cert += certified
            exact += recall_at_k(w, q, keys, 8) == 1
            if certified:
                self.assertEqual(recall_at_k(w, q, keys, 8), F(1))
        self.assertEqual(exact, 30)       # always exact in coupled census
        self.assertLess(cert, exact)      # certificate rarely fires

    def test_certificate_fires_when_gap_constant(self):
        # all dots >= 0 -> gap 0 for every key, margin > 0 certifies
        keys = [(F(5), F(5)), (F(4), F(4)), (F(1), F(1))]
        certified, margin, max_gap = margin_certificate(W, Q, keys, 1)
        self.assertTrue(certified)
        self.assertEqual(max_gap, F(0))

    def test_topk_tie_break_deterministic(self):
        self.assertEqual(topk_set([F(1), F(1), F(0)], 2), {0, 1})


if __name__ == "__main__":
    unittest.main()
