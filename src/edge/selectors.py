"""Demonstration-selection helpers: label-diverse selection, contrast pairs, and
character-n-gram similarity."""
import collections
import zlib

import numpy as np


def char_matrix(texts, D=4096, ngrams=(2, 3, 4)):
    """L2-normalised character-n-gram hashing vectors (stable crc32 hash, no
    sklearn). An alternative retrieval similarity (`similarity: charsim` in the
    config): character n-grams capture typos / format errors that a sentence
    embedding misses. Per-query orders are then
    `argsort(-(char_pool @ char_query))`."""
    M = np.zeros((len(texts), D), dtype=np.float32)
    for r, t in enumerate(texts):
        t = (t or '').lower()
        for n in ngrams:
            for k in range(len(t) - n + 1):
                M[r, zlib.crc32(t[k:k + n].encode()) % D] += 1.0
        nrm = np.linalg.norm(M[r])
        if nrm > 0:
            M[r] /= nrm
    return M


def diverse_neighbors_idx(order, labels, count, window):
    """`count` query-local demos made LABEL-DIVERSE within the top-`window`
    neighbourhood. Take the nearest `count`; if they already cover the window's
    labels, keep them (most similar, untouched). Otherwise round-robin the
    nearest-of-each-label (A,B,A,B / A,B,C,A,B,C ...) to maximise diversity. A
    single-label window has no diversity to add -> the nearest `count` (plain
    similarity). Returns fewer than `count` only if the pool itself is smaller.

    `order` = pool indices by descending similarity to the query; `labels` =
    label per pool index."""
    cand = list(order[:max(window, count)])
    distinct = []                                   # window labels, nearest-first
    for j in cand:
        if labels[j] not in distinct:
            distinct.append(labels[j])
    top = list(order[:count])
    if len({labels[j] for j in top}) >= min(count, len(distinct)):
        return top                                  # already diverse enough
    buckets = {l: [j for j in cand if labels[j] == l] for l in distinct}
    result, r = [], 0
    while len(result) < count and any(r < len(buckets[l]) for l in distinct):
        for l in distinct:                          # nearest of each label, then 2nd, ...
            if r < len(buckets[l]):
                result.append(buckets[l][r])
                if len(result) >= count:
                    break
        r += 1
    if len(result) < count:                          # pool smaller than `count`
        used = set(result)
        for j in order:
            if j not in used:
                result.append(j); used.add(j)
                if len(result) >= count:
                    break
    return result[:count]


def diverse_pool_idx(labels, count, rng):
    """`count` pool indices chosen for maximum LABEL DIVERSITY, ignoring
    similarity. Pick as many distinct labels as possible; when `count` exceeds
    the number of labels, round-robin across the label buckets (A,B,C,A,B,C ...)
    so labels repeat as little as possible. The label order and the choice
    within each bucket are random (seeded via `rng`), so when `count` is below
    the number of labels a random subset of labels is used. `labels` = label per
    pool index."""
    buckets = collections.defaultdict(list)
    for j, lab in enumerate(labels):
        buckets[lab].append(j)
    labs = list(buckets)
    rng.shuffle(labs)                                # random label order / subset
    for lab in labs:
        rng.shuffle(buckets[lab])                    # random within each bucket
    result, r = [], 0
    while len(result) < count and any(r < len(buckets[l]) for l in labs):
        for l in labs:                               # one per label per round
            if r < len(buckets[l]):
                result.append(buckets[l][r])
                if len(result) >= count:
                    break
        r += 1
    return result[:count]


def contrast_pair_idx(pool, order, window=10):
    """Indices (a, b) of the QUERY-LOCAL different-label contrast pair: the
    nearest pool demo of each of the first two labels (alphabetically) present in
    the query's top-`window` neighbourhood; any further labels are ignored. Returns
    None if the neighbourhood is single-label. `order` = pool indices by descending
    similarity, so each element is the closest demo carrying its label."""
    cand_labels = sorted({pool[j]['label'] for j in order[:window]})
    if len(cand_labels) < 2:
        return None
    la, lb = cand_labels[:2]
    a = next((j for j in order if pool[j]['label'] == la), None)   # nearest demo of la
    b = next((j for j in order if pool[j]['label'] == lb), None)   # nearest demo of lb
    return (a, b) if a is not None and b is not None else None


def contrast_pair_demos(pool, order, K, pv, window=10):
    """The K-2 nearest demos plus the query-local different-label pair adjacent to
    the query (similarity fallback if the neighbourhood is single-label). See
    `contrast_pair_idx`. Callers that need to de-duplicate the pair against the
    similarity fill should use `contrast_pair_idx` directly."""
    pair = contrast_pair_idx(pool, order, window)
    if pair is None:
        return [pool[j] for j in order[:K]]
    fill = [j for j in order if j not in pair][:K - 2]
    return [pool[j] for j in fill + list(pair)]
