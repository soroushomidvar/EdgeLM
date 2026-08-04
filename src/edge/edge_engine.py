"""The `edge` engine: boundary-aware few-shot selection.

Every query is answered from ONE prompt of `K` demonstrations, built from two
complementary components whose counts sum to `K` (the split comes from
`edge.ratio` in the config):

  1. DATA EDGE — demonstrations near a label boundary in the pool: the nearest
     neighbours made label-diverse within the top-`diverse_window`, so the prompt
     shows where the decision flips. A per-query boundary gate decides whether the
     neighbourhood actually holds a boundary (>=2 coherent local classes in the
     top-`gate_window`); if it does not, these slots fall back to the plain nearest
     neighbours.
  2. MODEL EDGE — the frozen model's OWN nearest zero-shot mistakes, mined once on
     the POOL (never test, so no leakage) and shown wrong->right:
     "<input> / A tempting but WRONG answer: X / Answer: Y".

The model's answer on that single prompt is taken directly.

An alternative selection is available for the data-edge slots: with
`diverse_neighbors=False` the prompt is instead the nearest demos with the last two
replaced by the tightest opposite-label contrast pair from the query's
top-`window` (`contrast_pair`), plus `model_mistake_count` corrections.

`route=True` selects the optional run-both-then-pick variant; the default is
`route=False` (the single prompt). Local provider only (needs token logits).
Returns answer strings aligned with `task.test`, so the harness scores them like
any mode.
"""
import collections
import json

import numpy as np
import torch

from src.edge.selectors import (contrast_pair_demos, contrast_pair_idx, diverse_neighbors_idx,
                                diverse_pool_idx, char_matrix)
from src.edge.prompts import SOLVED_HEADER, SOLVE_PREFIX, mistake_line
from src.edge.gates import gate as _boundary_gate

C_TOPC = 3        # candidate labels scored for a multiclass query
K_VOTE = 15       # neighbours that vote the candidate labels


class _CLScorer:
    """Shared constrained-likelihood scorer over one (pool, test) and model.

    Teacher-forces each candidate label's JSON answer onto the prompt and reads
    its summed token log-prob; ``predict`` returns the arg-max label and the
    top1-top2 margin per query. Used by both ``run_edge`` and ``run_baseline``
    so every mode is scored identically (only the demos differ)."""

    def __init__(self, task, pool_vec, test_vec, model, tok, tk, batch, max_len):
        self.task, self.model, self.tok, self.tk = task, model, tok, tk
        self.batch, self.max_len = batch, max_len
        self.pool, self.test = task.pool, task.test
        self.labelspace = sorted({x['label'] for x in self.pool})
        self.binary = len(self.labelspace) <= 2
        self.key = list(task.gold(self.test[0]).keys())[0]
        self.orders = [list(np.argsort(-(pool_vec @ test_vec[i])))
                       for i in range(len(self.test))]

    def chat(self, content):
        return self.tok.apply_chat_template([{"role": "user", "content": content}],
                                            tokenize=False, add_generation_prompt=True,
                                            **self.tk)

    def cand_text(self, c):
        return json.dumps({self.key: c}, ensure_ascii=False)

    def build(self, content, demos):
        """`demos` may hold task rows OR pre-rendered demo strings (mistake lines)."""
        parts = [self.task.INSTR]
        if demos:
            parts.append(SOLVED_HEADER)
            for d in demos:
                parts.append((d if isinstance(d, str) else self.task.demo_str(d)) + "\n")
        parts.append(SOLVE_PREFIX + content)
        return "\n".join(parts)

    @torch.no_grad()
    def score(self, prompts, targets):
        out = []
        for st in range(0, len(prompts), self.batch):
            ps, ts = prompts[st:st + self.batch], targets[st:st + self.batch]
            tlens = [max(1, len(self.tok(t, add_special_tokens=False).input_ids)) for t in ts]
            L = max(tlens) + 1
            enc = self.tok([p + t for p, t in zip(ps, ts)], return_tensors='pt',
                           padding=True, truncation=True, max_length=self.max_len).to(self.model.device)
            ids = enc['input_ids']
            T = ids.shape[1]
            logp = self.model(**enc, logits_to_keep=L).logits.float().log_softmax(-1)
            for i in range(len(ps)):
                tl = min(tlens[i], T - 1)
                tgt = ids[i, T - tl:T]
                steps = logp[i, (L - 1) - tl:(L - 1), :]
                out.append(float(steps.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum()))
        return out

    def cands(self, i):
        if self.binary:
            return self.labelspace
        q = self.test[i]
        if q.get('choices') and len(q['choices']) <= 12:
            return list(q['choices'])
        votes = collections.Counter(self.pool[j]['label'] for j in self.orders[i][:K_VOTE])
        return [lab for lab, _ in votes.most_common(C_TOPC)]

    def predict(self, idxs, demos_for):
        prompts, targets, owner = [], [], []
        for i in idxs:
            pr = self.chat(self.build(self.test[i]['content'], demos_for(i)))
            for c in self.cands(i):
                prompts.append(pr); targets.append(self.cand_text(c)); owner.append((i, c))
        lps = self.score(prompts, targets)
        by = collections.defaultdict(list)
        for (i, c), lp in zip(owner, lps):
            by[i].append((lp, c))
        preds, margins = {}, {}
        for i in idxs:
            ranked = sorted(by[i], reverse=True)
            preds[i] = ranked[0][1]
            margins[i] = ranked[0][0] - (ranked[1][0] if len(ranked) > 1 else ranked[0][0] - 5.0)
        return preds, margins


def run_baseline(task, pool_vec, test_vec, model, tok, tk, rng, *,
                 K=5, mode='similar', batch=8, max_len=4096):
    """Baseline demonstrations scored under the same constrained likelihood as
    `run_edge`, so every mode is comparable. mode: 'similar' | 'random' | 'diverse'
    | 'zeroshot'."""
    S = _CLScorer(task, pool_vec, test_vec, model, tok, tk, batch, max_len)
    pool, allidx = S.pool, list(range(len(S.test)))
    if mode == 'random':
        ridx = [rng.sample(range(len(pool)), min(K, len(pool))) for _ in allidx]
        demos_for = lambda i: [pool[j] for j in ridx[i]]
    elif mode == 'similar':
        demos_for = lambda i: [pool[j] for j in S.orders[i][:K]]
    elif mode == 'diverse':
        labs = [p['label'] for p in pool]             # label-balanced, similarity-free
        didx = [diverse_pool_idx(labs, K, rng) for _ in allidx]
        demos_for = lambda i: [pool[j] for j in didx[i]]
    elif mode == 'zeroshot':
        demos_for = lambda i: []          # no demonstrations: instruction + query only
    else:
        raise ValueError(f"mode must be 'similar', 'random', 'diverse' or 'zeroshot', got {mode!r}")
    preds, _ = S.predict(allidx, demos_for)
    return [S.cand_text(preds[i]) for i in allidx]


def run_edge(task, pool_vec, test_vec, model, tok, tk, rng, *,
             K=5, window=10, contrast_pair=True, model_mistake=True,
             model_mistake_count=1, contrast_similarity='mpnet', dedup_demos=True,
             diverse_neighbors=False, diverse_count=2, diverse_window=10,
             similarity='mpnet', data_edge_gate=True, gate_window=None,
             batch=8, max_len=4096, return_similar=False, route=False):
    S = _CLScorer(task, pool_vec, test_vec, model, tok, tk, batch, max_len)
    pool, test, orders = S.pool, S.test, S.orders
    chat, build, score, cand_text, predict = S.chat, S.build, S.score, S.cand_text, S.predict
    labelspace, binary = S.labelspace, S.binary

    # ---- retrieval similarity ----
    # Default path (`diverse_neighbors`): `similarity` governs every nearest-neighbour
    # lookup -- the data-edge selection and the nearest mined mistake.
    # Contrast-pair path: only the contrast pair uses `contrast_similarity`.
    rv_p, rv_t = pool_vec, test_vec
    if diverse_neighbors and similarity == 'charsim':
        rv_p = char_matrix(task.embed_texts(pool)); rv_t = char_matrix(task.embed_texts(test))
        orders = [list(np.argsort(-(rv_p @ rv_t[i]))) for i in range(len(test))]
    contrast_orders = orders
    if (not diverse_neighbors) and contrast_pair and contrast_similarity == 'charsim':
        Cp = char_matrix(task.embed_texts(pool)); Ct = char_matrix(task.embed_texts(test))
        contrast_orders = [list(np.argsort(-(Cp @ Ct[i]))) for i in range(len(test))]

    # ---- mine the model's own zero-shot mistakes on the POOL ----
    # Mined on the POOL only (never test), so retrieval can surface a pool
    # mistake but never a test query.
    err_pool, err_vec = [], None
    if model_mistake:
        val = list(range(len(pool)))                 # zero-shot over every pool item
        multi_cands = labelspace if binary else [
            lab for lab, _ in collections.Counter(x['label'] for x in pool).most_common(C_TOPC)]
        prompts, targets, owner = [], [], []
        for j in val:
            pr = chat(build(pool[j]['content'], []))
            for c in multi_cands:
                prompts.append(pr); targets.append(cand_text(c)); owner.append((j, c))
        lps = score(prompts, targets)
        byj = collections.defaultdict(list)
        for (j, c), v in zip(owner, lps):
            byj[j].append((v, c))
        err_pool = [(j, max(byj[j])[1], pool[j]['label'])
                    for j in val if max(byj[j])[1] != pool[j]['label']]
        err_vec = rv_p[[e[0] for e in err_pool]] if err_pool else None   # retrieval similarity

    def errcorr_topn(i, n):
        """the n nearest mined mistakes to query i (err_pool entries), capped at
        the bucket size."""
        if not err_pool or n <= 0:
            return []
        o = np.argsort(-(err_vec @ rv_t[i]))[:min(n, len(err_pool))]
        return [err_pool[int(k)] for k in o]

    def errcorr_render(e):
        j, wrong, gold = e
        return mistake_line(pool[j]['content'], cand_text(wrong), cand_text(gold))

    labels = [p['label'] for p in pool]

    def diverse_demos(i):
        """Two components, each with its own count, both retrieved with `similarity`:
        diverse_neighbors (label-diverse within the window) + model mistakes
        (wrong->right).

        With `data_edge_gate`, the diverse slots are routed per query by the boundary
        gate (coherent2): use the label-diverse contrast ONLY when the neighbourhood
        holds >=2 coherent local classes; otherwise fall back to the nearest
        (a lookup neighbourhood has no boundary to sharpen). The gate inspects the
        top-`gate_window` labels (falls back to `diverse_window` if unset); the
        contrast, when used, is picked within `diverse_window`."""
        if diverse_count > 0:
            if data_edge_gate:
                gw = gate_window if gate_window is not None else diverse_window
                depth = min(len(orders[i]), max(gw, 2))
                srow = rv_p @ rv_t[i]
                route = _boundary_gate(list(range(depth)),
                                       [labels[orders[i][r]] for r in range(depth)],
                                       srow[orders[i][:depth]], gw, diverse_count)
                div = (diverse_neighbors_idx(orders[i], labels, diverse_count, diverse_window)
                       if route == 'edge' else list(orders[i][:diverse_count]))
            else:
                div = diverse_neighbors_idx(orders[i], labels, diverse_count, diverse_window)
        else:
            div = []
        ents = errcorr_topn(i, model_mistake_count) if (model_mistake and err_pool) else []
        return [pool[j] for j in div] + [errcorr_render(e) for e in ents]

    def edge_demos(i):
        """Contrast-pair variant: similarity fill + contrast pair + `model_mistake_count` mistakes."""
        use_pair = contrast_pair
        use_mistake = model_mistake and bool(err_pool)
        n_mis = model_mistake_count if use_mistake else 0
        if dedup_demos:
            pair = contrast_pair_idx(pool, contrast_orders[i], window) if use_pair else None
            ents = errcorr_topn(i, n_mis)
            used = set(pair or ()) | {e[0] for e in ents}
            reserved = (2 if pair else 0) + (1 if use_mistake else 0)   # withheld from the fill
            fill = [j for j in orders[i] if j not in used][:max(0, K - reserved)]
            block = [pool[j] for j in fill]
            if pair:
                block += [pool[pair[0]], pool[pair[1]]]
            block += [errcorr_render(e) for e in ents]
            return block
        reserved = (2 if use_pair else 0) + (1 if use_mistake else 0)
        block = [pool[j] for j in orders[i][:max(0, K - reserved)]]
        if use_pair:
            block += list(contrast_pair_demos(pool, contrast_orders[i], K, pool_vec, window=window)[-2:])
        block += [errcorr_render(e) for e in errcorr_topn(i, n_mis)]
        return block

    demos_fn = diverse_demos if diverse_neighbors else edge_demos
    allidx = list(range(len(test)))
    p_x, m_x = predict(allidx, demos_fn)
    # similarity baseline (routing / return_similar): same total demo budget as the edge prompt
    K_sim = (diverse_count + (model_mistake_count if model_mistake else 0)
             if diverse_neighbors else K)
    if route or return_similar:
        p_sim, m_sim = predict(allidx, lambda i: [pool[j] for j in orders[i][:K_sim]])

    if route:
        # run-both-then-pick: agree -> keep; disagree -> take the more confident read
        final = {i: (p_sim[i] if p_sim[i] == p_x[i]
                     else (p_x[i] if m_x[i] > m_sim[i] else p_sim[i])) for i in allidx}
    else:
        # take the edge prompt's answer directly
        final = {i: p_x[i] for i in allidx}
    edge_out = [cand_text(final[i]) for i in allidx]
    if return_similar:
        return edge_out, [cand_text(p_sim[i]) for i in allidx]
    return edge_out
