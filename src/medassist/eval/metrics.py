"""Retrieval metrics over ranked chunk ids."""


def hit_at_k(ranked, gold, k):
    return float(any(c in gold for c in ranked[:k]))


def reciprocal_rank(ranked, gold):
    for i, c in enumerate(ranked, start=1):
        if c in gold:
            return 1.0 / i
    return 0.0


def percentile(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]
