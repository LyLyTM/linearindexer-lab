"""Exact rational model of folding weighted query heads (Linear Indexer idea).

Original scorer (lab definition, following the abstract's description):
    S(k) = sum_h w_h * ReLU(q_h . k)
Linear scorer (ReLU removed, heads folded into one query):
    q*   = sum_h w_h * q_h
    L(k) = q* . k = sum_h w_h * (q_h . k)          (exact identity)

Everything is fractions.Fraction; generation uses a seeded stdlib RNG over
small integers so every census number is reproducible.
"""
from fractions import Fraction
import random

F = Fraction


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), F(0))


def relu(x):
    return x if x > 0 else F(0)


def head_dots(queries, key):
    return [dot(q, key) for q in queries]


def original_score(weights, queries, key):
    return sum((w * relu(d) for w, d in zip(weights, head_dots(queries, key))), F(0))


def folded_query(weights, queries):
    d = len(queries[0])
    return tuple(sum((w * q[i] for w, q in zip(weights, queries)), F(0)) for i in range(d))


def linear_score(weights, queries, key):
    return dot(folded_query(weights, queries), key)


def gap(weights, queries, key):
    """S - L = -sum_h w_h * min(q_h.k, 0).  >= 0 when all w_h >= 0."""
    return original_score(weights, queries, key) - linear_score(weights, queries, key)


def negative_mass(weights, queries, key):
    """sum_h |w_h| * |min(q_h.k,0)| : an upper bound on |gap|."""
    return sum((abs(w) * abs(min(d, F(0))) for w, d in zip(weights, head_dots(queries, key))), F(0))


def ranking(scores):
    """Indices sorted by score desc, ties broken by index (deterministic)."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def topk_set(scores, k):
    return set(ranking(scores)[:k])


def all_scores(weights, queries, keys):
    """(original, linear, dots) computed in one pass over head dots."""
    dots = [head_dots(queries, key) for key in keys]
    s = [sum((w * relu(x) for w, x in zip(weights, ds)), F(0)) for ds in dots]
    l = [sum((w * x for w, x in zip(weights, ds)), F(0)) for ds in dots]
    return s, l, dots


def recall_at_k(weights, queries, keys, k):
    s, l, _ = all_scores(weights, queries, keys)
    return F(len(topk_set(s, k) & topk_set(l, k)), k)


def rerank_recall(weights, queries, keys, k, m):
    """Take top-m by linear score, rerank those by original score, recall@k."""
    s, l, _ = all_scores(weights, queries, keys)
    shortlist = ranking(l)[:m]
    picked = set(sorted(shortlist, key=lambda i: (-s[i], i))[:k])
    return F(len(picked & topk_set(s, k)), k)


def needed_shortlist(weights, queries, keys, k):
    """Smallest m whose rerank recall@k is exactly 1 (= worst linear rank
    among the original top-k)."""
    s, l, _ = all_scores(weights, queries, keys)
    lin_rank = {idx: r + 1 for r, idx in enumerate(ranking(l))}
    return max(lin_rank[i] for i in topk_set(s, k))


def scan_costs(H, N, d, m=None):
    """Multiply counts. Original: H*N*d. Linear: fold H*d + N*d.
    Rerank adds m*H*d (original scorer on the shortlist only)."""
    orig = H * N * d
    lin = H * d + N * d
    out = {"original": orig, "linear": lin, "speedup": F(orig, lin)}
    if m is not None:
        out["rerank"] = lin + m * H * d
        out["rerank_speedup"] = F(orig, lin + m * H * d)
    return out


def amdahl(fraction, speedup):
    """End-to-end speedup if `fraction` of runtime speeds up by `speedup`."""
    return F(1) / ((1 - fraction) + fraction / speedup)


def margin_certificate(weights, queries, keys, k):
    """Sufficient condition for exact top-k agreement: the linear-score
    margin between rank k and k+1 exceeds the largest possible gap
    difference. Returns (certified: bool, margin, max_gap)."""
    s, l, _ = all_scores(weights, queries, keys)
    g = [a - b for a, b in zip(s, l)]
    order = ranking(l)
    margin = l[order[k - 1]] - l[order[k]]
    max_gap = max(g) - min(g)
    return margin > max_gap, margin, max_gap


# ---------- deterministic generation ----------

def rand_vec(rng, d, lo=-3, hi=3):
    return tuple(F(rng.randint(lo, hi)) for _ in range(d))


def make_instance(rng, H, N, d, mode="independent", weight_mode="positive"):
    """Queries/keys with controlled sign coupling.

    mode:
      independent  - all entries iid uniform integers
      coupled      - keys share a common positive component along a shared
                     query direction (dots tend to share sign / be positive
                     for relevant keys): q_h = base + small noise,
                     k = a*base + noise with a >= 0 mostly
      anticorrelated - half the heads use +base, half -base, so a key that
                     excites one half suppresses the other (cancellation)
    weight_mode: positive (1..3), signed (-2..2 nonzero), concentrated
                 (one head weight H, rest 1), uniform (all 1)
    """
    if weight_mode == "positive":
        weights = [F(rng.randint(1, 3)) for _ in range(H)]
    elif weight_mode == "signed":
        weights = [F(rng.choice([-2, -1, 1, 2])) for _ in range(H)]
    elif weight_mode == "concentrated":
        weights = [F(1)] * H
        weights[0] = F(H)
    elif weight_mode == "uniform":
        weights = [F(1)] * H
    else:
        raise ValueError(weight_mode)

    if mode == "independent":
        queries = [rand_vec(rng, d) for _ in range(H)]
        keys = [rand_vec(rng, d) for _ in range(N)]
    elif mode in ("coupled", "anticorrelated"):
        base = rand_vec(rng, d, 1, 3)
        queries = []
        for h in range(H):
            sign = 1
            if mode == "anticorrelated" and h % 2 == 1:
                sign = -1
            queries.append(tuple(sign * base[i] + rng.randint(-1, 1) for i in range(d)))
        keys = []
        for _ in range(N):
            a = rng.randint(0, 3)  # relevance along base
            keys.append(tuple(a * base[i] + rng.randint(-2, 2) for i in range(d)))
    else:
        raise ValueError(mode)
    return weights, queries, keys


def census(trials, H, N, d, k, mode="independent", weight_mode="positive", seed=0):
    """Mean recall@k, exact-agreement rate, mean needed shortlist, mean
    negative-dot fraction over seeded instances. All Fraction."""
    rng = random.Random(seed)
    rec = F(0); exact = 0; need = F(0); neg = F(0); neg_top = F(0)
    for _ in range(trials):
        w, q, keys = make_instance(rng, H, N, d, mode, weight_mode)
        s, l, all_dots = all_scores(w, q, keys)
        r = F(len(topk_set(s, k) & topk_set(l, k)), k)
        rec += r
        exact += 1 if r == 1 else 0
        lin_rank = {idx: rnk + 1 for rnk, idx in enumerate(ranking(l))}
        need += max(lin_rank[i] for i in topk_set(s, k))
        neg += F(sum(1 for ds in all_dots for x in ds if x < 0), H * N)
        top = topk_set(s, k)
        neg_top += F(sum(1 for i in top for x in all_dots[i] if x < 0), H * k)
    return {
        "mean_recall": rec / trials,
        "exact_rate": F(exact, trials),
        "mean_needed_m": need / trials,
        "neg_frac": neg / trials,
        "neg_frac_topk": neg_top / trials,
    }
