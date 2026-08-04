"""Build the anomaly_detection task: per row, is this record normal or an
anomaly? Writes one CSV per dataset (label, content) under the task directory.
Usage:  python -m src.data_extra_tasks
"""
import csv
import os
import random
import warnings

warnings.filterwarnings('ignore')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS_CAP = 2000          # instances per anomaly dataset
NEG_PER_POS = 3          # normals kept per anomaly
CELL_CAP = 600


# KDDCup99 network-intrusion: categorical-rich records, normal vs attack. Builds
# one dataset per attack family (each: normal vs that family).
KDD_FAMILY = {
    'DoS': {'back', 'land', 'neptune', 'pod', 'smurf', 'teardrop'},
    'Probe': {'ipsweep', 'nmap', 'portsweep', 'satan'},
    'RareAttack': {'ftp_write', 'guess_passwd', 'imap', 'multihop', 'phf', 'spy',
                   'warezclient', 'warezmaster', 'buffer_overflow', 'loadmodule',
                   'perl', 'rootkit'},     # R2L + U2R categories
}


def build_anomaly(out_dir):
    from sklearn.datasets import fetch_openml
    rng = random.Random(42)
    try:
        d = fetch_openml(name='KDDCup99', version=1, as_frame=True)
    except Exception as e:
        print(f"  [fail] KDDCup99: {e}"); return
    X, y = d.data, d.target.astype(str).str.strip('.')
    cols = list(X.columns)
    content_all = [" | ".join(f"{c}: {X.iat[i, j]}" for j, c in enumerate(cols))[:CELL_CAP]
                   for i in range(len(X))]
    fam = {a: f for f, s in KDD_FAMILY.items() for a in s}
    by = {'normal': [], 'DoS': [], 'Probe': [], 'RareAttack': []}
    for i in range(len(X)):
        lab = y.iloc[i]
        g = 'normal' if lab == 'normal' else fam.get(lab)
        if g:
            by[g].append(content_all[i])
    for g in by:
        rng.shuffle(by[g])

    counts = {}
    datasets = {'KDD-DoS': by['DoS'], 'KDD-Probe': by['Probe'],
                'KDD-RareAttack': by['RareAttack']}
    os.makedirs(out_dir, exist_ok=True)
    for ds, anom in datasets.items():
        rng.shuffle(anom)
        pos = anom[:ROWS_CAP // (NEG_PER_POS + 1)]
        neg = by['normal'][:NEG_PER_POS * len(pos)]
        inst = [('anomaly', c) for c in pos] + [('normal', c) for c in neg]
        rng.shuffle(inst)
        with open(os.path.join(out_dir, f'{ds}.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['label', 'content']); w.writerows(inst)
        counts[ds] = (len(inst), len(pos))
    print(f"wrote {len(counts)} per-dataset CSVs -> {out_dir}")
    for ds, (n, a) in counts.items():
        print(f"  {ds:<16} n={n:>5} anomaly={a} ({100*a/max(1,n):.0f}%)")


if __name__ == '__main__':
    build_anomaly(os.path.join(ROOT, 'data', 'anomaly_detection'))
