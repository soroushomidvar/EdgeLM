"""Reusable evaluation building blocks: build a task by name, the 80/20 split, a
per-dataset view of a task, the metrics (accuracy / balanced accuracy / F1), and
the model loader.
"""
import os
import random

import numpy as np

import src.edge as E
from src.edge.common import balanced_acc
from src.edge.models import resolve as resolve_model

# canonical task name -> formulation class
TASK_MAP = {
    'error_detection': 'CellED', 'data_imputation': 'PairImpute',
    'entity_matching': 'HardEM', 'schema_matching': 'ValentineSM',
    'anomaly_detection': 'AnomalyDetect',
}

# default retrieval embedder
EMBEDDER = 'sentence-transformers/all-mpnet-base-v2'
ALL = {'enabled': False}


def contrast_sim(task, root=None):
    """Resolve the per-task retrieval similarity (mpnet | charsim) from the
    config: top-level `similarity` map, falling back to
    edge.contrast_similarity."""
    import yaml
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = yaml.safe_load(open(os.path.join(root, 'config/config.yaml')))
    cs = cfg.get('similarity')
    if cs is None:
        cs = (cfg.get('edge') or {}).get('contrast_similarity') or {}
    if not isinstance(cs, dict):
        cs = {'default': cs}
    return cs.get(task, cs.get('default', 'mpnet'))


def ratio_for(ratio_map, task):
    """(diverse, mistake) RATIO (relative weights) for a task from a BY-TASK
    `ratio` map ({task|default: {diverse,mistake}}); unlisted -> `default`."""
    d = (ratio_map or {}).get(task) or (ratio_map or {}).get('default') or {}
    return d.get('diverse', 2), d.get('mistake', 3)


def split_ratio(pd, pm, K):
    """Scale the (diverse:mistake) ratio to a total of K demos -- rounded to the
    closest split, with a MINIMUM of 1 for each component (so 1 <= diverse <= K-1).
    K=1 can't keep both >=1, so it goes to the larger side."""
    if K <= 0:
        return 0, 0
    if K == 1:
        return (1, 0) if pd >= pm else (0, 1)
    tot = pd + pm
    d = round(K * pd / tot) if tot else K // 2
    d = max(1, min(K - 1, d))
    return d, K - d


def edge_budget(root=None):
    """Default edge demo budget K from config.edge.K (fallback 5)."""
    import yaml
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return (yaml.safe_load(open(os.path.join(root, 'config/config.yaml'))).get('edge') or {}).get('K', 5)


def gate_window(root=None):
    """Neighbours the boundary gate inspects (config.edge.gate_window; falls back to
    diverse_window, then 10). Separate from the diverse-selection window."""
    import yaml
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ec = (yaml.safe_load(open(os.path.join(root, 'config/config.yaml'))).get('edge') or {})
    return ec.get('gate_window', ec.get('diverse_window', 10))


def edge_counts(task, K, root=None, dataset=None, model=None):
    """(diverse, mistake) counts for a K-demo budget, plus the diverse window and dedup.

    With config.edge.per_dataset_ratio set, the split is taken per (model, dataset) from
    config/edge_ratios.yaml and used as exact counts (a component may be 0); a stored split
    summing to a different K is rescaled. Otherwise, or when that pair is not listed, the
    per-task config.edge.ratio is scaled to K.
    """
    import yaml
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ec = (yaml.safe_load(open(os.path.join(root, 'config/config.yaml'))).get('edge') or {})
    d = m = None
    if ec.get('per_dataset_ratio') and dataset and model:
        rf = os.path.join(root, 'config/edge_ratios.yaml')
        if os.path.exists(rf):
            r = ((yaml.safe_load(open(rf)) or {}).get(model) or {}).get(dataset)
            if r:
                d, m = int(r.get('diverse', 0)), int(r.get('mistake', 0))
                s = d + m
                if s and s != K:
                    d = max(0, round(K * d / s)); m = K - d
    if d is None:
        d, m = split_ratio(*ratio_for(ec.get('ratio'), task), K)
    return d, m, ec.get('diverse_window', 10), ec.get('dedup_demos', True)


def run_config(records, **extra):
    """Build a Config-sheet dict from the records + config.yaml (similarity, edge
    parts). Pass extra report keys via **extra."""
    import yaml
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = yaml.safe_load(open(os.path.join(root, 'config/config.yaml')))
    ec = cfg.get('edge') or {}
    blk = lambda n: ec.get(n) if isinstance(ec.get(n), dict) else {}
    df = (ec.get('ratio') or {}).get('default', {})
    edge_summary = (f"diverse+mistake, K={ec.get('K')} split by per-task ratio (default "
                    f"{df.get('diverse')}:{df.get('mistake')}), "
                    f"window={ec.get('diverse_window')}, dedup={ec.get('dedup_demos')}")
    d = {
        'model': records[0].get('model', '') if records else '',
        'tasks': ", ".join(sorted({r['task'] for r in records})),
        'datasets': ", ".join(sorted({r['dataset'] for r in records})),
        'seeds': ", ".join(map(str, sorted({r['seed'] for r in records}))),
        'test_cap (max n_test)': max((r.get('n_test', 0) for r in records), default=''),
        'similarity (per task)': cfg.get('similarity') or ec.get('contrast_similarity'),
        'edge': edge_summary,
        'embedder': cfg.get('embedder'),
    }
    d.update(extra)
    return d


def char_orders(sub, pool, test, idx):
    """Per-query pool ordering by char-n-gram similarity (charsim retrieval)."""
    from src.edge.selectors import char_matrix
    Cp, Ct = char_matrix(sub.embed_texts(pool)), char_matrix(sub.embed_texts(test))
    return [list(np.argsort(-(Cp @ Ct[i]))) for i in idx]


def build_task(task, root, rng, n_test, pool_cap, skip=None):
    """Build one task by canonical name. `skip` (list of dataset names) drops
    those datasets."""
    f = TASK_MAP[task]
    D = lambda *p: os.path.join(root, 'data', *p)
    if f == 'CellED':
        return E.CellED(D('error_detection'), rng, n_test, pool_cap, skip=skip)
    if f == 'PairImpute':
        return E.PairImpute(root, rng, n_test, pool_cap, skip=skip)
    if f == 'HardEM':
        return E.HardEM(D('entity_matching'), rng, n_test, pool_cap, skip=skip)
    if f == 'ValentineSM':
        return E.ValentineSM(D('schema_matching'), rng, n_test, pool_cap, skip=skip)
    return E.AnomalyDetect(D('anomaly_detection'), rng, n_test, pool_cap, skip=skip)


_ICAP = ...                       # sentinel: not yet read from config


def instance_cap(root=None):
    """Per-dataset cap on prediction instances (config `data.instance_cap`).

    None = no cap."""
    global _ICAP
    if _ICAP is ...:
        import yaml
        root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cfg = yaml.safe_load(open(os.path.join(root, 'config/config.yaml'))) or {}
        _ICAP = (cfg.get('data') or {}).get('instance_cap')
    return _ICAP


def split_8020(insts, seed, test_cap, cap=...):
    """Cap `insts` to `data.instance_cap` (plain random, seeded with `seed`), then
    shuffle with `seed`; pool = first 80%, test = next min(20%, test_cap).

    The cap is drawn with the run seed, so a re-run with the same seed yields the
    same instances and a different seed a different draw. It is applied BEFORE the
    split, so pool and test are both subsets of the same capped sample."""
    if cap is ...:
        cap = instance_cap()
    if cap and len(insts) > cap:
        keep = sorted(random.Random(seed).sample(range(len(insts)), cap))
        insts = [insts[i] for i in keep]
    idx = list(range(len(insts)))
    random.Random(seed).shuffle(idx)
    cut = int(round(0.8 * len(insts)))
    pool = [insts[i] for i in idx[:cut]]
    test = [insts[i] for i in idx[cut:cut + min(len(insts) - cut, test_cap)]]
    return pool, test


class Sub:
    """A per-dataset view of a parent task: its own pool/test, but the parent's
    prompt/serialization/scoring (INSTR, demo_str, gold, score, pos_label, ...)."""

    def __init__(self, parent, pool, test):
        self._p = parent
        self.pool, self.test = pool, test
        self.INSTR = parent.INSTR
        self.name = parent.name
        self.metric = parent.metric
        self.pos_label = getattr(parent, 'pos_label', None)

    def __getattr__(self, name):
        if name == '_p':
            raise AttributeError(name)
        return getattr(self._p, name)

    def gold(self, x):
        return self._p.gold(x)

    def demo_str(self, x):
        return self._p.demo_str(x)

    def embed_texts(self, items):
        return self._p.embed_texts(items)

    def score(self, pred, x):
        return self._p.score(pred, x)


def task_f1(task, outs, scores):
    """Per-task F1 metrics as a dict: {'f1': positive-class F1} for binary tasks
    (per-instance correctness fully determines the binary confusion matrix), or
    {'f1_macro', 'f1_weighted'} for multiclass tasks with a pred_gold parser,
    else {}."""
    golds = [x['label'] for x in task.test]
    pos = getattr(task, 'pos_label', None)
    if pos is not None and len(set(golds)) <= 2:
        TP = sum(1 for i, g in enumerate(golds) if g == pos and scores[i] >= 0.5)
        FN = sum(1 for i, g in enumerate(golds) if g == pos and scores[i] < 0.5)
        FP = sum(1 for i, g in enumerate(golds) if g != pos and scores[i] < 0.5)
        d = 2 * TP + FP + FN
        return {'f1': (2 * TP / d) if d else 0.0}
    if hasattr(task, 'pred_gold'):
        from sklearn.metrics import f1_score
        pairs = [task.pred_gold(outs[i], task.test[i]) for i in range(len(task.test))]
        preds, gl = [p for p, _ in pairs], [g for _, g in pairs]
        labels = sorted(set(gl))
        return {'f1_macro': float(f1_score(gl, preds, labels=labels, average='macro', zero_division=0)),
                'f1_weighted': float(f1_score(gl, preds, labels=labels, average='weighted', zero_division=0))}
    return {}


def metrics(task, outs):
    """Returns (accuracy, balanced_accuracy, f1_dict) for predictions `outs`."""
    scores = [task.score(outs[i], task.test[i]) for i in range(len(task.test))]
    acc = float(np.mean(scores)) if scores else 0.0
    by = {}
    for i, q in enumerate(task.test):
        by.setdefault(q['label'], []).append(scores[i])
    return acc, balanced_acc(by), task_f1(task, outs, scores)


def load_model(model):
    """Resolve a models.yaml key (or literal path) and load (model, tok, tk,
    tag) ready for the edge engine. Local/GPU only."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.utils.imputation_prompt import thinking_off_kwargs
    _, path = resolve_model(model)
    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    lm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map='cuda').eval()
    return lm, tok, thinking_off_kwargs(tok), os.path.basename(path)


def load_embedder(name=EMBEDDER):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)
