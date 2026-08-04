"""Run the wrangling tasks end-to-end: load, retrieve, generate, score, report
(one report per task).
"""
import argparse
import json
import os
import random
import re
import sys

import torch
# Optional per-process GPU memory cap, for sharing one GPU between jobs.
_mem_frac = os.environ.get('GPU_MEM_FRACTION')
if _mem_frac and torch.cuda.is_available():
    try:
        torch.cuda.set_per_process_memory_fraction(float(_mem_frac))
    except Exception:
        pass
import numpy as np

# repo root on path so `from src.utils...` works when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.edge.common import balanced_acc
from src.edge.selectors import char_matrix, diverse_pool_idx
from src.edge.report import write_excel
from src.edge.edge_engine import run_edge, run_baseline
from src.eval import ratio_for, split_ratio, edge_counts, Sub
from src.edge.allocate import select_allocation, stored_allocation, store_allocation
from src.edge.prompts import SOLVED_HEADER, SOLVE_PREFIX, CHOICES_PREFIX
from src.edge.tasks import (CellED, PairImpute, HardEM, ValentineSM, AnomalyDetect)

# task name -> formulation class name (also accepted as a --task alias)
TASK_MAP = {'error_detection': 'CellED', 'data_imputation': 'PairImpute',
            'entity_matching': 'HardEM', 'schema_matching': 'ValentineSM',
            'anomaly_detection': 'AnomalyDetect'}


def _build_task(name, a, root, rng, imp_datasets):
    """Build one task by its canonical name."""
    skip = None
    if name == 'error_detection':
        return CellED(a.ed_dir or os.path.join(root, 'data', 'error_detection'),
                      rng, a.n_test, a.pool_cap, skip=skip)
    if name == 'data_imputation':
        return PairImpute(root, rng, a.n_test, a.pool_cap, datasets=imp_datasets, skip=skip)
    if name == 'entity_matching':
        return HardEM(a.em_csv or os.path.join(root, 'data', 'entity_matching'),
                      rng, a.n_test, a.pool_cap, skip=skip)
    if name == 'schema_matching':
        return ValentineSM(a.sm_csv or os.path.join(root, 'data', 'schema_matching'),
                           rng, a.n_test, a.pool_cap, skip=skip)
    if name == 'anomaly_detection':
        return AnomalyDetect(os.path.join(root, 'data', 'anomaly_detection'),
                             rng, a.n_test, a.pool_cap, skip=skip)
    raise ValueError(f"unknown or disabled task: {name!r} "
                     f"(active: {', '.join(TASK_MAP)})")


def _score_and_record(outs, task, task_name, mode, a, summary_rows, details):
    """Score predictions, append the jsonl record, and stash the details."""
    scores = [task.score(outs[i], task.test[i]) for i in range(len(task.test))]
    accuracy = float(np.mean(scores))
    by_lab = {}
    for i, q in enumerate(task.test):
        by_lab.setdefault(q['label'], []).append(scores[i])
    bal_accuracy = balanced_acc(by_lab)
    score = bal_accuracy if task.metric == 'balanced_accuracy' else accuracy
    per_ds = {}
    for i, q in enumerate(task.test):
        per_ds.setdefault(q.get('ds', 'all'), []).append(scores[i])
    rec = {"task": task_name, "formulation": task.name, "mode": mode,
           "metric": task.metric, "score": score,
           "accuracy": round(accuracy, 4), "balanced_accuracy": round(bal_accuracy, 4),
           "n_test": len(task.test), "K": a.K, "seed": a.seed, "provider": a.provider,
           "model": os.path.basename(a.model),
           "per_dataset": {d: float(np.mean(v)) for d, v in per_ds.items()}}
    with open(a.out, 'a') as f:
        f.write(json.dumps(rec) + "\n")
    summary_rows.append(rec)
    details[mode] = [
        {"dataset": q.get('ds', 'all'),
         "gold": json.dumps(task.gold(q), ensure_ascii=False),
         "prediction": (outs[i] or '').strip()[:300],
         "score": round(float(scores[i]), 4)}
        for i, q in enumerate(task.test)]
    print(f"[done] {task.name} {mode}: acc={accuracy:.4f} bal={bal_accuracy:.4f} "
          f"(metric={task.metric.split('_')[0]}) {rec['per_dataset']}", flush=True)

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(
        description="Reads config/config.yaml for defaults; any flag overrides it.")
    ap.add_argument('--config', default=os.path.join(HERE, '..', '..', 'config', 'config.yaml'))
    ap.add_argument('--task', '--formulation', dest='task', default=None,
                    help='single task to run (overrides config `tasks`/`task`)')
    ap.add_argument('--tasks', default=None,
                    help="comma-separated tasks to run (or 'all' for the active set)")
    ap.add_argument('--provider', default=None,
                    choices=['local', 'openai', 'openrouter'])
    ap.add_argument('--model', default=None)
    ap.add_argument('--embedder', default=None,
                    help='sentence-transformer for demo retrieval (default mpnet)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--ed_dir', default=None,
                    help='CellED data dir (default data/error_detection)')
    ap.add_argument('--em_csv', default=None,
                    help='entity_matching data dir (default data/entity_matching)')
    ap.add_argument('--sm_csv', default=None,
                    help='schema_matching data dir (default data/schema_matching)')
    ap.add_argument('--modes', nargs='+', default=None)
    ap.add_argument('--contrast_window', type=int, default=None,
                    help="edge: search the opposite-label contrast pair within the "
                         "query's top-N nearest (default 10); similarity fallback if none")
    ap.add_argument('--contrast_similarity', choices=['mpnet', 'charsim'], default=None,
                    help="edge: similarity used to pick the contrast pair, for ALL tasks "
                         "(mpnet=semantic, charsim=char-n-gram). Overrides the per-task "
                         "edge.contrast_similarity map in the config.")
    ap.add_argument('--contrast_pair', dest='contrast_pair', action='store_true', default=None,
                    help="edge: include the boundary contrast pair (replaces last 2 demos)")
    ap.add_argument('--no_contrast_pair', dest='contrast_pair', action='store_false',
                    help="edge: drop the contrast pair")
    ap.add_argument('--dedup_demos', dest='dedup_demos', action='store_true', default=None,
                    help="edge: ensure similarity/contrast_pair/mistake never repeat a demo (default on)")
    ap.add_argument('--no_dedup_demos', dest='dedup_demos', action='store_false',
                    help="edge: select components independently (they may then repeat a demo)")
    ap.add_argument('--model_mistake_count', type=int, default=None,
                    help="edge: how many nearest mistakes to stack from the bucket (overrides the "
                         "per-task config count for ALL tasks)")
    ap.add_argument('--diverse_count', type=int, default=None,
                    help="edge: label-diverse boundary demos (overrides the per-task config for ALL tasks)")
    ap.add_argument('--model_mistake', dest='model_mistake', action='store_true', default=None,
                    help="edge: include the model's wrong->right mistakes (fills the model-edge slots)")
    ap.add_argument('--no_model_mistake', dest='model_mistake', action='store_false',
                    help="edge: drop the model-mistake demo")
    ap.add_argument('--K', type=int, default=None)
    ap.add_argument('--n_test', type=int, default=None)
    ap.add_argument('--pool_cap', type=int, default=None)
    ap.add_argument('--batch', type=int, default=None)
    ap.add_argument('--max_new', type=int, default=None)
    ap.add_argument('--max_len', type=int, default=None)
    ap.add_argument('--seed', type=int, default=None)
    a = ap.parse_args()
    root = os.path.join(HERE, '..', '..')

    # config defaults < CLI overrides
    import yaml
    cfg = {}
    if a.config and os.path.isfile(a.config):
        cfg = yaml.safe_load(open(a.config)) or {}
    ev = cfg.get('eval') or {}
    dt = cfg.get('data') or {}

    def pick(cli, *cfg_vals, fallback=None):
        if cli is not None:
            return cli
        for v in cfg_vals:
            if v is not None:
                return v
        return fallback

    # tasks to run: --tasks/--task (CLI) | config `tasks`/`task` | 'all' = every task
    raw_tasks = a.tasks or a.task or cfg.get('tasks') or cfg.get('task')
    if not raw_tasks:
        ap.error('set `tasks:`/`task:` in the config or pass --tasks/--task')
    if isinstance(raw_tasks, str):
        raw_tasks = (list(TASK_MAP) if raw_tasks == 'all'
                     else [t.strip() for t in raw_tasks.split(',') if t.strip()])
    inv = {v: k for k, v in TASK_MAP.items()}            # formulation aliases -> task name
    task_names = [inv.get(t, t) for t in raw_tasks]
    a.model = pick(a.model, cfg.get('model'))
    if not a.model:
        ap.error('set `model:` in the config file or pass --model (a models.yaml key or HF id/path)')
    # resolve a models.yaml registry key -> concrete model + its provider
    from src.edge.models import resolve as _resolve_model
    reg_provider, a.model = _resolve_model(a.model)
    a.provider = pick(a.provider, cfg.get('provider'), fallback=(reg_provider or 'local'))
    a.embedder = pick(a.embedder, cfg.get('embedder'),
                      fallback='sentence-transformers/all-mpnet-base-v2')
    a.out = pick(a.out, cfg.get('out'), fallback='results/results.jsonl')
    a.modes = pick(a.modes, cfg.get('modes'), fallback=['zero', 'random', 'similar', 'edge'])
    edge_cfg = cfg.get('edge') or {}
    blk = lambda n: edge_cfg.get(n) if isinstance(edge_cfg.get(n), dict) else {}
    # Two components (data edge + model edge). The demo budget K is split per task by
    # edge.ratio (keyed by task name, with a `default`), resolved in the run loop.
    # This path is active whenever a ratio block exists.
    a.ratio_map = edge_cfg.get('ratio') or {}
    a.per_dataset_ratio = bool(edge_cfg.get('per_dataset_ratio'))
    a.diverse_neighbors = bool(a.ratio_map) or a.per_dataset_ratio
    a.edge_K = a.K if a.K is not None else edge_cfg.get('K', 5)   # budget (--K overrides)
    a.diverse_window = edge_cfg.get('diverse_window', 10)
    a.gate_window = edge_cfg.get('gate_window', a.diverse_window)
    # --no_model_mistake is a global kill-switch; otherwise the task's mistake count
    # (0 = off) decides whether mistakes are mined and shown.
    a.model_mistake = pick(a.model_mistake, edge_cfg.get('model_mistake'), fallback=None)
    a.dedup_demos = pick(a.dedup_demos, edge_cfg.get('dedup_demos'), fallback=True)
    # contrast pair (used when diverse_neighbors is off)
    a.contrast_window = pick(a.contrast_window, edge_cfg.get('contrast_window'), fallback=10)
    a.contrast_pair = pick(a.contrast_pair, edge_cfg.get('contrast_pair'), fallback=True)
    # similarity: TOP-LEVEL per-task {default,<task>: mpnet|charsim} map -- used by the
    # similarity mode AND every edge part. Falls back to edge.contrast_similarity.
    sim = cfg.get('similarity')
    if sim is None:
        sim = edge_cfg.get('contrast_similarity')
    a.similarity_map = sim if isinstance(sim, dict) else ({'default': sim} if sim else {})
    a.K = pick(a.K, ev.get('K'), fallback=6)
    a.n_test = pick(a.n_test, ev.get('test_size'), ev.get('n_test'))
    a.pool_cap = pick(a.pool_cap, ev.get('pool_size'), ev.get('pool_cap'))
    a.batch = pick(a.batch, ev.get('batch'), fallback=8)
    a.max_new = pick(a.max_new, ev.get('max_new'), fallback=32)
    a.max_len = pick(a.max_len, ev.get('max_len'), fallback=6144)
    a.seed = pick(a.seed, ev.get('seed'), fallback=42)
    a.ed_dir = pick(a.ed_dir, dt.get('error_detection_dir'))
    a.em_csv = pick(a.em_csv, dt.get('entity_matching_csv'))
    a.sm_csv = pick(a.sm_csv, dt.get('schema_matching_csv'))
    imp_datasets = dt.get('imputation_datasets')
    for attr in ('ed_dir', 'em_csv', 'sm_csv'):
        v = getattr(a, attr)
        if v and not os.path.isabs(v):
            setattr(a, attr, os.path.join(root, v))
    os.makedirs(os.path.dirname(os.path.join(root, a.out)) or '.', exist_ok=True)
    if not os.path.isabs(a.out):
        a.out = os.path.join(root, a.out)
    rng = random.Random(a.seed)

    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(a.embedder)
    print(f"[embedder] {a.embedder}", flush=True)

    # ---- generation backend (loaded once, reused across tasks) --------------
    if a.provider == 'local':
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from src.utils.imputation_prompt import thinking_off_kwargs
        tok = AutoTokenizer.from_pretrained(a.model, use_fast=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = 'left'
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                     device_map='cuda')
        model.eval()
        tk = thinking_off_kwargs(tok)

        def generate(contents):
            prompts = [tok.apply_chat_template([{"role": "user", "content": c}],
                                               tokenize=False,
                                               add_generation_prompt=True, **tk)
                       for c in contents]
            outs = []
            for st in range(0, len(prompts), a.batch):
                enc = tok(prompts[st:st + a.batch], return_tensors='pt',
                          padding=True, truncation=True,
                          max_length=a.max_len).to(model.device)
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=a.max_new,
                                         do_sample=False,
                                         pad_token_id=tok.pad_token_id)
                L = enc['input_ids'].shape[1]
                outs += [tok.decode(gen[i, L:], skip_special_tokens=True)
                         for i in range(gen.shape[0])]
            return outs
    elif a.provider in ('openai', 'openrouter'):
        try:
            from dotenv import load_dotenv
            load_dotenv(os.path.join(root, '.env'))
        except ImportError:
            pass
        from openai import OpenAI
        if a.provider == 'openrouter':
            key = os.environ.get('OPENROUTER_API_KEY')
            if not key:
                ap.error('OPENROUTER_API_KEY not set (env or .env)')
            client = OpenAI(api_key=key, base_url='https://openrouter.ai/api/v1')
        else:
            key = os.environ.get('OPENAI_API_KEY')
            if not key:
                ap.error('OPENAI_API_KEY not set (env or .env)')
            client = OpenAI(api_key=key)

        def _one(content):
            for attempt in (1, 2):
                try:
                    r = client.chat.completions.create(
                        model=a.model, temperature=0, max_tokens=a.max_new,
                        messages=[{"role": "user", "content": content}])
                    return r.choices[0].message.content or ''
                except Exception as e:
                    if attempt == 2:
                        print(f"[api error] {e}", flush=True)
            return ''

        def generate(contents):
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(8, max(1, a.batch))) as ex:
                return list(ex.map(_one, contents))
    else:
        ap.error(f"provider must be local | openai | openrouter, got {a.provider!r}")

    if a.diverse_neighbors:
        ov = [f"{n}={v}" for n, v in (('diverse', a.diverse_count),
                                      ('mistake', a.model_mistake_count)) if v is not None]
        print(f"[edge] data-edge + model-edge; per-task counts from config"
              + (f" (CLI override: {', '.join(ov)})" if ov else "")
              + f" | window={a.diverse_window} dedup={a.dedup_demos}", flush=True)
    else:
        print(f"[edge] contrast_pair | contrast_window={a.contrast_window}", flush=True)
    print(f"[tasks] {', '.join(task_names)}", flush=True)

    # ---- run each task (same loaded model; one Excel per task) --------------
    for task_name in task_names:
        rng = random.Random(a.seed)                      # per-task reproducibility
        task = _build_task(task_name, a, root, rng, imp_datasets)
        print(f"[load] {task_name} ({task.name}): test={len(task.test)} "
              f"pool={len(task.pool)}", flush=True)
        pool_vec = emb.encode(task.embed_texts(task.pool), normalize_embeddings=True,
                              show_progress_bar=False)
        test_vec = emb.encode(task.embed_texts(task.test), normalize_embeddings=True,
                              show_progress_bar=False)
        # per-task retrieval similarity (mpnet or charsim) -- used by the similarity mode
        # AND every edge part. --contrast_similarity (CLI) overrides every task.
        sim = (a.contrast_similarity or
               a.similarity_map.get(task_name, a.similarity_map.get('default', 'mpnet')))
        # Component counts per dataset. With edge.per_dataset_ratio the split comes from
        # config/edge_ratios.yaml keyed by (model tag, dataset); a pair that is not listed
        # yet is selected by pool cross-validation and written back. Otherwise the fixed
        # edge.ratio is scaled to K. Either way the two counts sum to K, so the baselines
        # use the same budget.
        mtag = os.path.basename(a.model)
        _alloc = {}

        def _counts_for(ds):
            if ds in _alloc:
                return _alloc[ds]
            d_c = m_c = None
            if a.per_dataset_ratio and ds is not None:
                got = stored_allocation(mtag, ds, root)
                if got is None:                          # not selected yet -> pool-CV, then cache
                    items = [p for p in task.pool if p.get('ds') == ds]
                    if len(items) >= a.edge_K + 8:
                        idxs = [i for i, p in enumerate(task.pool) if p.get('ds') == ds]
                        print(f"[edge] {task_name}/{ds}: no stored split, selecting by pool-CV "
                              f"over {len(items)} pool items", flush=True)
                        got = select_allocation(task, items, pool_vec[idxs], model, tok, tk,
                                                K=a.edge_K, similarity=sim,
                                                diverse_window=a.diverse_window,
                                                gate_window=a.gate_window, batch=a.batch,
                                                max_len=a.max_len, seed=a.seed)
                        if got and got[0] is not None:
                            store_allocation(mtag, ds, got[0], got[1], root)
                            print(f"[edge] {task_name}/{ds}: selected diverse={got[0]} "
                                  f"mistake={got[1]} -> saved to config/edge_ratios.yaml", flush=True)
                        else:
                            got = None
                if got:
                    d_c, m_c = got
            if d_c is None:                              # configured fixed split
                d_c, m_c, _, _ = edge_counts(task_name, a.edge_K, root, dataset=None, model=mtag)
            if a.diverse_count is not None: d_c = a.diverse_count
            if a.model_mistake_count is not None: m_c = a.model_mistake_count
            if a.model_mistake is False: m_c = 0        # --no_model_mistake kill-switch
            _alloc[ds] = (d_c, m_c)
            return _alloc[ds]

        diverse_c, mistake_c = _counts_for(None)        # fixed-ratio fallback counts
        Ktask = (diverse_c + mistake_c) if a.diverse_neighbors else a.K
        if a.diverse_neighbors:
            where = 'per (model, dataset) from edge_ratios.yaml' if a.per_dataset_ratio \
                else f"fixed edge.ratio diverse={diverse_c} mistake={mistake_c}"
            print(f"[edge] {task_name}: split {where} (K={Ktask}, similarity={sim})", flush=True)
        rv_p, rv_t = pool_vec, test_vec
        if sim == 'charsim':
            rv_p = char_matrix(task.embed_texts(task.pool))
            rv_t = char_matrix(task.embed_texts(task.test))
        pool_labels = [p['label'] for p in task.pool]      # for the diverse mode
        summary_rows, details = [], {}
        for mode in a.modes:
            if mode == 'edge':
                # boundary-aware few-shot: the data edge (label-diverse, gated) plus
                # the model's own wrong->right mistakes. Needs token logits.
                if a.provider != 'local':
                    print("[edge] needs token logits; skipping for cloud provider",
                          flush=True)
                    continue
                # group queries by their resolved split, so a fixed ratio stays a single
                # pass and only genuinely differing per-dataset splits cost an extra one
                groups = {}
                for ti, q in enumerate(task.test):
                    groups.setdefault(_counts_for(q.get('ds')), []).append(ti)
                per_ds = {q.get('ds', 'all'): _counts_for(q.get('ds')) for q in task.test}
                print(f"[edge] {task_name}: splits "
                      + ', '.join(f"{d}={x}/{y}" for d, (x, y) in sorted(per_ds.items())), flush=True)
                outs = [None] * len(task.test)
                for (d_c, m_c), idxs in groups.items():
                    view = task if len(idxs) == len(task.test) else \
                        Sub(task, task.pool, [task.test[i] for i in idxs])
                    o = run_edge(view, pool_vec, test_vec[idxs], model, tok, tk,
                                 random.Random(a.seed), K=(d_c + m_c),
                                 window=a.contrast_window,
                                 contrast_pair=a.contrast_pair,
                                 model_mistake=(m_c > 0),
                                 model_mistake_count=m_c,
                                 contrast_similarity=sim, dedup_demos=a.dedup_demos,
                                 diverse_neighbors=a.diverse_neighbors,
                                 diverse_count=d_c,
                                 diverse_window=a.diverse_window, similarity=sim,
                                 gate_window=a.gate_window,
                                 batch=a.batch, max_len=a.max_len)
                    for k, i in enumerate(idxs):
                        outs[i] = o[k]
                _score_and_record(outs, task, task_name, mode, a, summary_rows, details)
                continue
            if a.provider == 'local':
                # same constrained-likelihood scoring as edge, so all modes are comparable
                outs = run_baseline(task, rv_p, rv_t, model, tok, tk, random.Random(a.seed),
                                    K=Ktask, mode=('zeroshot' if mode == 'zero' else mode),
                                    batch=a.batch, max_len=a.max_len)
                _score_and_record(outs, task, task_name, mode, a, summary_rows, details)
                continue
            # hosted API: no token logits, so generate a label instead
            contents = []
            for ti, q in enumerate(task.test):
                if mode == 'zero':
                    demos = []
                elif mode == 'random':
                    idx = rng.sample(range(len(task.pool)), min(Ktask, len(task.pool)))
                    demos = [task.pool[j] for j in idx]
                elif mode == 'diverse':
                    idx = diverse_pool_idx(pool_labels, Ktask, rng)
                    demos = [task.pool[j] for j in idx]
                else:                                          # similar
                    order = list(np.argsort(-(rv_p @ rv_t[ti])))
                    demos = [task.pool[j] for j in order[:Ktask]]
                parts = [task.INSTR]
                if demos:
                    parts.append(SOLVED_HEADER)
                    for d in demos:
                        parts.append(task.demo_str(d) + "\n")
                parts.append(SOLVE_PREFIX + q['content'])
                if q.get('choices'):
                    parts.append(CHOICES_PREFIX + ", ".join(q['choices']))
                contents.append("\n".join(parts))

            outs = generate(contents)
            _score_and_record(outs, task, task_name, mode, a, summary_rows, details)

        xlsx = re.sub(r'\.jsonl$', '', a.out) + f"_{task_name}_s{a.seed}.xlsx"
        write_excel(xlsx, summary_rows, details,
                    {'task': task_name, 'formulation': task.name,
                     'provider': a.provider, 'model': a.model, 'out': a.out,
                     'modes': a.modes, 'contrast_window': a.contrast_window,
                     'eval': {'K': a.K, 'test_size': a.n_test,
                              'pool_size': a.pool_cap, 'batch': a.batch,
                              'max_new': a.max_new, 'max_len': a.max_len,
                              'seed': a.seed},
                     'data': {'imputation_datasets': imp_datasets}})
        print(f"[excel] {xlsx}", flush=True)


if __name__ == '__main__':
    main()
