"""Per-query gate for the data-edge component.

A label counts as a coherent local class when it appears at least `m` times among
the query's top-`W` neighbours. Signature:

    gate(order, labels, sims, W, d) -> 'edge' | 'similar'

where `order` is the pool indices by descending similarity to the query. `sims`
and `d` are accepted for a uniform signature.
"""
import collections


def _counts(order, labels, W):
    w = min(int(W), len(order))
    c = collections.Counter(labels[order[r]] for r in range(w))
    return w, c


def coherent2(order, labels, sims, W, d, m=2):
    """Route to the data edge when >=2 coherent local classes are present,
    otherwise to the nearest neighbours."""
    w, c = _counts(order, labels, W)
    ncoh = sum(1 for v in c.values() if v >= m)
    return 'edge' if ncoh >= 2 else 'similar'


gate = coherent2
