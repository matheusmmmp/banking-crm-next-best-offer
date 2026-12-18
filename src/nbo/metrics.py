"""Ranking metric primitives; all query IDs must be explicit."""
from collections.abc import Iterable, Mapping, Sequence
from typing import Hashable

def apk(actual: Iterable[str], predicted: Sequence[str], k: int = 7) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if len(set(predicted)) != len(predicted):
        raise ValueError("duplicate predicted product")
    truth = set(actual)
    if not truth:
        return 0.0
    hits = 0
    total = 0.0
    for rank, product in enumerate(predicted[:k], start=1):
        if product in truth:
            hits += 1
            total += hits / rank
    return total / min(k, len(truth))

def mapk(actual: Mapping[Hashable, Iterable[str]],
         predicted: Mapping[Hashable, Sequence[str]], k: int = 7) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    if not actual:
        raise ValueError("no labeled queries")
    if set(predicted) - set(actual):
        raise ValueError("predictions contain queries outside labeled population")
    return sum(apk(a, predicted.get(q, []), k) for q, a in actual.items()) / len(actual)
