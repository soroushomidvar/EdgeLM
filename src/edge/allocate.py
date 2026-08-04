"""Pool cross-validation for the (diverse : mistake) split of the K demo budget.

`select_allocation` picks the split that maximises balanced accuracy on a held-out,
stratified slice of a dataset's own pool, using the same gated selection and
constrained-likelihood scoring as a real run. Nothing from the test set is touched:
the slice and the mined mistakes both come from the pool, and mistakes are mined on
the training part only, so a held-out query can never retrieve its own mistake.

`stored_allocation` / `store_allocation` read and write config/edge_ratios.yaml,
keyed by model tag then dataset, so a split is selected once and reused.
"""
import collections
import os
import random

import numpy as np
import yaml

from src.edge.edge_engine import _CLScorer
from src.edge.gates import gate as _boundary_gate
from src.edge.prompts import mistake_line
from src.edge.selectors import char_matrix, diverse_neighbors_idx

NBR = 15          # neighbours the gate inspects when routing a held-out query
HCAP = 150        # upper bound on the held-out slice


def _ratios_path(root):
    return os.path.join(root, 'config', 'edge_ratios.yaml')


def stored_allocation(model, dataset, root):
    """The stored (diverse, mistake) split for this (model, dataset), or None."""
    p = _ratios_path(root)
    if not os.path.exists(p):
        return None
    r = ((yaml.safe_load(open(p)) or {}).get(model) or {}).get(dataset)
    if not r:
        return None
    return int(r.get('diverse', 0)), int(r.get('mistake', 0))


def store_allocation(model, dataset, diverse, mistake, root):
    """Record a selected split in config/edge_ratios.yaml.

    Keeps the file's leading comment block, its existing key order and its
    one-line-per-dataset layout; new entries are appended.
    """
    p = _ratios_path(root)
    head, reg = [], {}
    if os.path.exists(p):
        lines = open(p).read().split('\n')
        for ln in lines:                                  # leading comments / blanks
            if ln.startswith('#') or not ln.strip():
                head.append(ln)
            else:
                break
        reg = yaml.safe_load('\n'.join(lines[len(head):])) or {}
    reg.setdefault(model, {})[dataset] = {'diverse': int(diverse), 'mistake': int(mistake)}
    out = list(head)
    while out and not out[-1].strip():                    # drop trailing blanks
        out.pop()
    for mdl, entries in reg.items():
        out.append(f"{mdl}:")
        for ds, r in entries.items():
            out.append(f"  {ds}: {{diverse: {int(r['diverse'])}, mistake: {int(r['mistake'])}}}")
    with open(p, 'w') as f:
        f.write('\n'.join(out).rstrip() + '\n')


def select_allocation(task, pool_items, pool_vec, model, tok, tk, *, K, similarity='mpnet',
                      diverse_window=5, gate_window=5, batch=8, max_len=4096, seed=42):
    """Choose (diverse, mistake) for one dataset by pool cross-validation.

    Sweeps every split of the K budget, scores each on the held-out slice with the
    gated selection, and returns the argmax. Falls back to (None, None) when the pool
    is too small to cross-validate, so the caller can use its configured default.
    """
    from src.eval import Sub
    n = len(pool_items)
    labels_all = [x['label'] for x in pool_items]
    by_lab = collections.defaultdict(list)
    for j, lab in enumerate(labels_all):
        by_lab[lab].append(j)

    rng = random.Random(seed * 13 + 7)
    hcap = min(HCAP, max(K + 2, int(0.2 * n)))
    H = sorted({j for js in by_lab.values()
                for j in rng.sample(js, min(max(1, round(hcap * len(js) / n)), len(js)))})
    train = [j for j in range(n) if j not in set(H)]
    if len(train) < K + 2 or len(H) < 6:
        return None, None

    tr_items = [pool_items[j] for j in train]
    h_items = [pool_items[j] for j in H]
    sub = Sub(task, tr_items, h_items)
    sc = _CLScorer(sub, pool_vec[train], pool_vec[H], model, tok, tk, batch, max_len)

    # retrieval matrices for the configured similarity
    if similarity == 'charsim':
        rv_p = char_matrix(sub.embed_texts(tr_items))
        rv_t = char_matrix(sub.embed_texts(h_items))
    else:
        rv_p, rv_t = pool_vec[train], pool_vec[H]
    sim_m = rv_p @ rv_t.T
    order = [list(np.argsort(-sim_m[:, i])) for i in range(len(H))]
    sims = [sim_m[order[i], i] for i in range(len(H))]
    lab_tr = [x['label'] for x in tr_items]

    # mistakes mined on the TRAIN part only (never the held-out slice)
    mine = Sub(task, tr_items, tr_items)
    ms = _CLScorer(mine, pool_vec[train], pool_vec[train], model, tok, tk, batch, max_len)
    tr_idx = list(range(len(tr_items)))
    preds, _ = ms.predict(tr_idx, lambda _: [])
    err = [(j, ms.cand_text(preds[j]), ms.cand_text(tr_items[j]['label']))
           for j in tr_idx if mine.score(ms.cand_text(preds[j]), tr_items[j]) < 0.5]
    err_vec = rv_p[[e[0] for e in err]] if err else None

    def mistakes_for(i, m):
        if not err or m <= 0:
            return []
        o = np.argsort(-(err_vec @ rv_t[i]))[:min(m, len(err))]
        return [mistake_line(tr_items[err[int(k)][0]]['content'], err[int(k)][1], err[int(k)][2])
                for k in o]

    cidx = list(range(len(H)))
    depth = [min(NBR, len(order[i])) for i in cidx]
    routes = [_boundary_gate(list(range(depth[i])), [lab_tr[order[i][r]] for r in range(depth[i])],
                             np.array(sims[i][:depth[i]]), gate_window, None) for i in cidx]
    gold = [h_items[i]['label'] for i in cidx]

    def balanced(pred):
        buckets = collections.defaultdict(list)
        for i in cidx:
            buckets[gold[i]].append(int(sub.score(sc.cand_text(pred[i]), h_items[i])))
        return float(np.mean([np.mean(v) for v in buckets.values()])) if buckets else 0.0

    best, best_ba = (None, None), -1.0
    for d in range(1, K + 1):
        m = K - d
        near, _ = sc.predict(cidx, lambda i, d=d, m=m:
                             [tr_items[j] for j in order[i][:d]] + mistakes_for(i, m))
        div, _ = sc.predict(cidx, lambda i, d=d, m=m:
                            [tr_items[j] for j in diverse_neighbors_idx(order[i], lab_tr, d, diverse_window)]
                            + mistakes_for(i, m))
        gated = {i: (div[i] if routes[i] == 'edge' else near[i]) for i in cidx}
        ba = balanced(gated)
        if ba > best_ba + 1e-9:
            best_ba, best = ba, (d, m)
    return best
