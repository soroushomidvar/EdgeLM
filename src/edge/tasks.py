"""Task formulations for the data wrangling tasks."""
import json
import os
import re

import numpy as np
import pandas as pd

from src.edge.common import norm, resolve_size, parse_json_obj, yesno, matchlab
from src.edge.prompts import (ERROR_DETECTION_INSTR, DATA_IMPUTATION_INSTR,
                              ENTITY_MATCHING_INSTR, SCHEMA_MATCHING_INSTR,
                              ANOMALY_DETECTION_INSTR, answer_line)


class CellED:
    INSTR = ERROR_DETECTION_INSTR
    name = 'CellED'
    metric = 'balanced_accuracy'
    pos_label = 'yes'        # positive class for F1 (a cell that IS an error)

    def __init__(self, raha_dir, rng, n_test, pool_cap, skip=None):
        self.rng = rng
        skip = set(skip or [])
        insts = []
        for ds in sorted(os.listdir(raha_dir)):
            if ds in skip:
                continue
            dd = os.path.join(raha_dir, ds)
            if not os.path.isfile(os.path.join(dd, 'dirty.csv')):
                continue
            dirty = pd.read_csv(os.path.join(dd, 'dirty.csv'), dtype=str).fillna('')
            clean = pd.read_csv(os.path.join(dd, 'clean.csv'), dtype=str).fillna('')
            m = min(len(dirty.columns), len(clean.columns))
            clean = clean.iloc[:, :m]
            clean.columns = list(dirty.columns[:m])
            cols = list(dirty.columns[:m])
            # One instance per non-empty cell; the test/pool sizing below subsamples.
            n = min(len(dirty), len(clean))
            for i in range(n):
                row_txt = " | ".join(f"{k}: {dirty.at[i, k]}" for k in cols)[:600]
                for c in cols:
                    dv = str(dirty.at[i, c]).strip()
                    if dv == '':
                        continue
                    lab = 'yes' if dv != str(clean.at[i, c]).strip() else 'no'
                    insts.append({'ds': ds, 'col': c, 'val': dv, 'row': row_txt,
                                  'label': lab,
                                  'content': (f"Column: {c}\nTarget cell value: '{dv}'\n"
                                              f"Row: {row_txt}")})
        # per dataset: balanced test (equal error/clean); pool = the rest, ~1:4 error:clean
        by = {}
        for x in insts:
            by.setdefault((x['ds'], x['label']), []).append(x)
        for v in by.values():
            rng.shuffle(v)
        ds_names = sorted(set(x['ds'] for x in insts))
        self.test, self.pool = [], []
        for ds in ds_names:
            err, ok = by.get((ds, 'yes'), []), by.get((ds, 'no'), [])
            avail = 2 * min(len(err), len(ok))
            per = max(2, resolve_size(n_test, avail, default=32) // 2)
            pool_n = resolve_size(pool_cap, len(ok) - per, default=400)
            self.test += err[:per] + ok[:per]
            self.pool += err[per:per + max(1, pool_n // 4)] + ok[per:per + pool_n]
        rng.shuffle(self.test)

    def embed_texts(self, items):
        return [f"{x['ds']} {x['col']} {x['val']}" for x in items]

    def gold(self, x):
        return {"error": x['label']}

    def demo_str(self, x):
        return answer_line(x['content'], json.dumps(self.gold(x)))


    def score(self, pred_text, x):
        return float(yesno(parse_json_obj(pred_text), 'error') == x['label'])


# ---------------------------------------------------------------------------
# Data imputation: predict a masked categorical cell
# ---------------------------------------------------------------------------

class PairImpute:
    name = 'PairImpute'
    metric = 'accuracy'

    def __init__(self, root, rng, n_test, pool_cap, datasets=None, skip=None):
        import yaml
        self.rng = rng
        skip = set(skip or [])
        reg = yaml.safe_load(open(os.path.join(root, 'config', 'datasets.yaml')))
        # datasets.yaml is organised by task; PairImpute reads its section.
        reg = reg.get('data_imputation', reg)
        self.test, self.pool = [], []
        # default to every registered imputation dataset (minus `skip`); the
        # `data.imputation_datasets` selects which datasets are active.
        names = [d for d in (list(datasets) if datasets else list(reg.keys())) if d not in skip]
        for ds in names:
            p = reg[ds]
            df = pd.read_csv(os.path.join(root, p['input_path']))
            df = df.sample(frac=1, random_state=42).reset_index(drop=True)
            tgt = p['target_column']
            split = int(len(df) * 0.8)
            tr = df.iloc[:split].reset_index(drop=True)
            te = df.iloc[split:].reset_index(drop=True)
            per = resolve_size(n_test, len(te), default=40)
            pool_n = resolve_size(pool_cap, len(tr), default=400)
            if len(tr) > pool_n:
                tr = tr.sample(n=pool_n, random_state=42).reset_index(drop=True)
            attrs = [c for c in tr.columns if c != tgt]
            choices = sorted(tr[tgt].dropna().astype(str).unique())
            choices = choices if len(choices) <= 40 else None

            def rstr(r):
                return " | ".join(f"{a}: {r[a]}" for a in attrs)[:600]
            for _, r in tr.iterrows():
                self.pool.append({'ds': ds, 'label': str(r[tgt]), 'tgt': tgt,
                                  'content': f"{rstr(r)} -> {tgt}: <MISSING>",
                                  'rowtxt': rstr(r), 'choices': choices,
                                  'attrs': {a: str(r[a]) for a in attrs}})
            for _, r in te.sample(n=min(per, len(te)), random_state=42).iterrows():
                self.test.append({'ds': ds, 'label': str(r[tgt]), 'tgt': tgt,
                                  'content': f"{rstr(r)} -> {tgt}: <MISSING>",
                                  'rowtxt': rstr(r), 'choices': choices,
                                  'attrs': {a: str(r[a]) for a in attrs}})
        self.INSTR = DATA_IMPUTATION_INSTR

    def embed_texts(self, items):
        return [f"{x['ds']} {x['rowtxt']}" for x in items]

    def gold(self, x):
        return {"value": x['label']}

    def demo_str(self, x):
        return answer_line(x['content'], json.dumps(self.gold(x), ensure_ascii=False))


    def score(self, pred_text, x):
        o = parse_json_obj(pred_text) or {}
        return float(norm(o.get('value', '')) == norm(x['label']))

    def pred_gold(self, pred_text, x):
        """(predicted, gold) normalized labels — for macro/weighted-F1 (multiclass)."""
        o = parse_json_obj(pred_text) or {}
        return norm(o.get('value', '')), norm(x['label'])


# ---------------------------------------------------------------------------
# Entity matching on the structured DeepMatcher benchmarks (tableA/tableB +
# labelled pairs). Attributes are first-class columns and the prompt is rendered
# here (one markdown table per entity).
# ---------------------------------------------------------------------------

def _em_md(rec):
    """Render a {attribute: value} record as a one-row markdown table."""
    cols = list(rec.keys())
    return ("| " + " | ".join(cols) + " |\n"
            "|" + "|".join("---" for _ in cols) + "|\n"
            "| " + " | ".join(str(rec[c]) for c in cols) + " |")


class HardEM:
    name = 'HardEM'
    metric = 'balanced_accuracy'
    INSTR = ENTITY_MATCHING_INSTR
    pos_label = 'match'      # positive class for F1
    CAP = 2500               # per-dataset cap, stratified so the match ratio is kept

    def __init__(self, em_dir, rng, n_test, pool_cap, skip=None):
        skip = set(skip or [])
        insts = []
        for ds in sorted(os.listdir(em_dir)):
            d = os.path.join(em_dir, ds)
            if ds in skip or not os.path.isfile(os.path.join(d, 'pairs.csv')):
                continue
            A = pd.read_csv(os.path.join(d, 'tableA.csv')).set_index('id')
            B = pd.read_csv(os.path.join(d, 'tableB.csv')).set_index('id')
            attrs = list(A.columns)
            pairs = pd.read_csv(os.path.join(d, 'pairs.csv')).to_dict('records')
            rng.shuffle(pairs)
            pos = [r for r in pairs if int(r['label']) == 1]
            neg = [r for r in pairs if int(r['label']) == 0]
            frac = min(1.0, self.CAP / max(1, len(pairs)))
            keep = pos[:max(1, round(len(pos) * frac))] + neg[:max(1, round(len(neg) * frac))]
            for r in keep:
                la, lb = A.loc[r['ltable_id']], B.loc[r['rtable_id']]
                arec = {c: ('' if pd.isna(la[c]) else str(la[c])) for c in attrs}
                brec = {c: ('' if pd.isna(lb[c]) else str(lb[c])) for c in attrs}
                insts.append({'ds': ds,
                              'label': 'match' if int(r['label']) == 1 else 'non-match',
                              'A_rec': arec, 'B_rec': brec, 'fields': attrs,
                              'A': _em_md(arec), 'B': _em_md(brec),
                              'content': self.render(arec, brec)})
        rng.shuffle(insts)
        nt = resolve_size(n_test, len(insts), default=96)
        pn = resolve_size(pool_cap, len(insts) - nt, default=400)
        self.test, self.pool = insts[:nt], insts[nt:nt + pn]

    @staticmethod
    def render(a_rec, b_rec, fields=None):
        """Render a record pair as the few-shot content. `fields` optionally
        selects and orders the attributes shown."""
        if fields is not None:
            a_rec = {k: a_rec.get(k, '') for k in fields}
            b_rec = {k: b_rec.get(k, '') for k in fields}
        return f"Entity A:\n{_em_md(a_rec)}\n\nEntity B:\n{_em_md(b_rec)}"

    def embed_texts(self, items):
        return [x['content'][:800] for x in items]

    def gold(self, x):
        return {"label": x['label']}

    def demo_str(self, x):
        return answer_line(x['content'], json.dumps(self.gold(x)))


    def score(self, pred_text, x):
        return float(matchlab(parse_json_obj(pred_text)) == x['label'])


# ---------------------------------------------------------------------------
# Schema matching as column-pair classification (Valentine benchmark)
# ---------------------------------------------------------------------------
class ValentineSM:
    name = 'ValentineSM'
    metric = 'balanced_accuracy'
    INSTR = SCHEMA_MATCHING_INSTR
    pos_label = 'match'      # positive class for F1

    def __init__(self, data_dir, rng, n_test, pool_cap, skip=None):
        import glob
        skip = set(skip or [])
        insts = []
        for path in sorted(glob.glob(os.path.join(data_dir, '*.csv'))):
            ds = os.path.splitext(os.path.basename(path))[0]
            if ds in skip:
                continue
            df = pd.read_csv(path, keep_default_na=False)
            for _, r in df.iterrows():
                x = {'ds': ds, 'label': str(r['label']),
                     'source_col': str(r['source_col']), 'source_values': str(r['source_values']),
                     'target_col': str(r['target_col']), 'target_values': str(r['target_values'])}
                x['content'] = self.render(x)
                insts.append(x)
        rng.shuffle(insts)
        nt = resolve_size(n_test, len(insts), default=96)
        pn = resolve_size(pool_cap, len(insts) - nt, default=400)
        self.test, self.pool = insts[:nt], insts[nt:nt + pn]

    @staticmethod
    def render(x):
        """Render a column pair (name + sample values) as the few-shot content."""
        return (f"Column A: {x['source_col']}\nValues: {x['source_values']}\n"
                f"Column B: {x['target_col']}\nValues: {x['target_values']}")

    def embed_texts(self, items):
        return [x['content'] for x in items]

    def gold(self, x):
        return {"label": x['label']}

    def demo_str(self, x):
        return answer_line(x['content'], json.dumps(self.gold(x)))

    def score(self, pred_text, x):
        return float(matchlab(parse_json_obj(pred_text)) == x['label'])


# ---------------------------------------------------------------------------
# Flat-CSV tasks (built by src/data_extra_tasks.py): one `<dataset>.csv` per
# dataset with (label, content).
# ---------------------------------------------------------------------------
class _FlatCSV:
    INSTR = None
    KEY = 'label'
    CHOICES = None        # set -> multiclass candidate set on every instance
    metric = 'balanced_accuracy'

    def __init__(self, data_dir, rng, n_test, pool_cap, skip=None):
        import glob
        skip = set(skip or [])
        insts = []
        for path in sorted(glob.glob(os.path.join(data_dir, '*.csv'))):
            ds = os.path.splitext(os.path.basename(path))[0]
            if ds in skip:
                continue
            df = pd.read_csv(path)
            for _, r in df.iterrows():
                x = {'ds': ds, 'label': str(r['label']), 'content': str(r['content'])}
                if self.CHOICES:
                    x['choices'] = self.CHOICES
                insts.append(x)
        rng.shuffle(insts)
        nt = resolve_size(n_test, len(insts), default=96)
        pn = resolve_size(pool_cap, len(insts) - nt, default=400)
        self.test, self.pool = insts[:nt], insts[nt:nt + pn]

    def embed_texts(self, items):
        return [x['content'] for x in items]

    def gold(self, x):
        return {self.KEY: x['label']}

    def demo_str(self, x):
        return answer_line(x['content'], json.dumps(self.gold(x)))

    def score(self, pred_text, x):
        o = parse_json_obj(pred_text) or {}
        return float(str(o.get(self.KEY, '')).strip().lower() == x['label'].strip().lower())

    def pred_gold(self, pred_text, x):
        o = parse_json_obj(pred_text) or {}
        return str(o.get(self.KEY, '')).strip().lower(), x['label'].strip().lower()


class AnomalyDetect(_FlatCSV):
    name = 'AnomalyDetect'
    INSTR = ANOMALY_DETECTION_INSTR
    KEY = 'label'
    pos_label = 'anomaly'    # positive class for F1
