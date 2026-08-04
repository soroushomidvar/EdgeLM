"""Download the structured DeepMatcher entity-matching benchmarks as clean
entity CSVs (tableA, tableB, labelled pairs), so attributes stay first-class
columns.

Layout written under data/entity_matching/<dataset>/:
    tableA.csv   left entities  (id + attribute columns)
    tableB.csv   right entities (id + attribute columns)
    pairs.csv    ltable_id, rtable_id, label   (train+valid+test combined)

Source: pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured
(Köpcke et al. 2010; Mudgal et al. 2018, DeepMatcher).
"""
import io
import os
import urllib.request

import pandas as pd

BASE = "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured"
# dataset -> source folder
DATASETS = {
    'Amazon-Google': 'Amazon-Google',
    'DBLP-ACM': 'DBLP-ACM',
    'Walmart-Amazon': 'Walmart-Amazon',
}


def _get(url):
    print(f"  GET {url}")
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def build(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, folder in DATASETS.items():
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        tA = pd.read_csv(io.BytesIO(_get(f"{BASE}/{folder}/exp_data/tableA.csv")))
        tB = pd.read_csv(io.BytesIO(_get(f"{BASE}/{folder}/exp_data/tableB.csv")))
        pairs = pd.concat([pd.read_csv(io.BytesIO(_get(f"{BASE}/{folder}/exp_data/{s}.csv")))
                           for s in ('train', 'valid', 'test')], ignore_index=True)
        tA.to_csv(os.path.join(d, 'tableA.csv'), index=False)
        tB.to_csv(os.path.join(d, 'tableB.csv'), index=False)
        pairs.to_csv(os.path.join(d, 'pairs.csv'), index=False)
        attrs = [c for c in tA.columns if c != 'id']
        print(f"  [ok] {name}: A={len(tA)} B={len(tB)} pairs={len(pairs)} "
              f"match={int((pairs.label == 1).sum())} ({100*(pairs.label == 1).mean():.1f}%) "
              f"attrs={attrs}")


if __name__ == '__main__':
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build(os.path.join(root, 'data', 'entity_matching'))
