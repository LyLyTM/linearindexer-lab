"""Benchmark tables for linearindexer-lab. Run: python3 -m benchmarks.bench"""
from fractions import Fraction as F
import random
import time

from linearindexer.core import (
    amdahl, census, folded_query, gap, linear_score, make_instance,
    margin_certificate, needed_shortlist, original_score, recall_at_k,
    rerank_recall, scan_costs,
)


def dec(x, n=4):
    return f"{float(x):.{n}f}"


def main():
    t0 = time.time()

    print("== 1. Folding identity and gap (exact) ==")
    w = [F(1), F(1)]
    q = [(F(1), F(0)), (F(0), F(1))]
    for key in [(F(10), F(-9)), (F(2), F(2)), (F(-3), F(-4))]:
        print(f"  key={tuple(str(x) for x in key)} S={original_score(w, q, key)} "
              f"L={linear_score(w, q, key)} gap={gap(w, q, key)}")
    rng = random.Random(0)
    bad = 0
    for _ in range(50):
        w2, q2, keys = make_instance(rng, 8, 32, 8)
        qs = folded_query(w2, q2)
        for key in keys:
            direct = sum((wi * sum((a * b for a, b in zip(qi, key)), F(0))
                          for wi, qi in zip(w2, q2)), F(0))
            folded = sum((a * b for a, b in zip(qs, key)), F(0))
            bad += direct != folded
    print(f"  identity violations over 50x32 keys: {bad}")

    print("== 2. Sign coupling census (H=8 N=64 d=8 k=8, 200 trials) ==")
    for mode in ["coupled", "independent", "anticorrelated"]:
        c = census(200, H=8, N=64, d=8, k=8, mode=mode, seed=1)
        print(f"  {mode:15s} recall@8={dec(c['mean_recall'])} exact={dec(c['exact_rate'],3)} "
              f"mean_needed_m={dec(c['mean_needed_m'],2)} neg_frac={dec(c['neg_frac'],3)} "
              f"neg_frac_topk={dec(c['neg_frac_topk'],3)}")

    print("== 3. Head-count scaling, independent (N=128 d=8 k=16, 60 trials) ==")
    for H in [2, 4, 8, 16, 32, 64]:
        c = census(60, H=H, N=128, d=8, k=16, mode="independent", seed=2)
        print(f"  H={H:3d} recall@16={dec(c['mean_recall'])} exact={dec(c['exact_rate'],3)} "
              f"mean_needed_m={dec(c['mean_needed_m'],1)} neg_frac_topk={dec(c['neg_frac_topk'],3)}")

    print("== 4. Head-weight structure (H=8 N=64 d=8 k=8, 200 trials) ==")
    for wm in ["concentrated", "positive", "uniform", "signed"]:
        c = census(200, H=8, N=64, d=8, k=8, mode="independent", weight_mode=wm, seed=3)
        print(f"  {wm:13s} recall@8={dec(c['mean_recall'])} exact={dec(c['exact_rate'],3)} "
              f"mean_needed_m={dec(c['mean_needed_m'],2)}")

    print("== 5. Rerank shortlist enlargement (H=8 N=64 k=8, 100 trials) ==")
    for mode in ["independent", "anticorrelated"]:
        rng = random.Random(5)
        ms = [8, 12, 16, 24, 32, 48, 64]
        acc = {m: F(0) for m in ms}
        for _ in range(100):
            w2, q2, keys = make_instance(rng, 8, 64, 8, mode)
            for m in ms:
                acc[m] += rerank_recall(w2, q2, keys, 8, m)
        print(f"  {mode:15s} " + " ".join(f"m={m}:{dec(acc[m]/100)}" for m in ms))

    print("== 6. k scaling, independent (H=8 N=64 d=8, 80 trials) ==")
    for k in [1, 4, 8, 16, 32]:
        c = census(80, H=8, N=64, d=8, k=k, seed=7)
        print(f"  k={k:3d} recall={dec(c['mean_recall'])} mean_needed_m={dec(c['mean_needed_m'],1)}")

    print("== 7. Adversarial fillers: no fixed shortlist enlargement suffices ==")
    for nfill in [0, 1, 4, 9, 99]:
        keys = [(F(10), F(-9))] + [(F(2), F(2))] * nfill
        print(f"  fillers={nfill:3d} recall@1={recall_at_k(w, q, keys, 1)} "
              f"needed_m={needed_shortlist(w, q, keys, 1)} (N={len(keys)})")

    print("== 8. Scan cost and Amdahl (H=64, N=262144, d=128) ==")
    for m in [None, 1024, 4096, 16384]:
        c = scan_costs(64, 262144, 128, m=m)
        extra = f" rerank_speedup={dec(c['rerank_speedup'],2)}x" if m else ""
        print(f"  m={m} original={c['original']} linear={c['linear']} "
              f"scan_speedup={dec(c['speedup'],2)}x{extra}")
    a = amdahl(F(333, 1000), F(104, 10))
    print(f"  Amdahl: 33.3% of runtime at 10.4x -> end-to-end {a} = {dec(a)}x "
          f"(abstract reports 1.39x TTFT; gap = overhead/other stages)")

    print("== 9. Margin certificate vs actual exactness; folded-query cancellation ==")
    for mode in ["coupled", "independent"]:
        rng = random.Random(11)
        cert = exact = 0
        for _ in range(60):
            w2, q2, keys = make_instance(rng, 8, 64, 8, mode)
            cert += margin_certificate(w2, q2, keys, 8)[0]
            exact += recall_at_k(w2, q2, keys, 8) == 1
        print(f"  {mode:15s} certified={cert}/60 exact_agreement={exact}/60")
    for mode in ["coupled", "independent", "anticorrelated"]:
        rng = random.Random(13)
        ratio = F(0)
        for _ in range(60):
            w2, q2, _ = make_instance(rng, 8, 8, 8, mode)
            qs = folded_query(w2, q2)
            ratio += F(sum(abs(x) for x in qs)) / sum(
                abs(wi) * sum(abs(x) for x in qi) for wi, qi in zip(w2, q2))
        print(f"  {mode:15s} |q*|_1 / sum|w_h q_h|_1 = {dec(ratio/60)}")

    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
