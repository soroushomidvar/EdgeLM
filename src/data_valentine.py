"""Build the schema-matching datasets from the Valentine benchmark.

Valentine (Koutras et al., ICDE 2021; data DOI 10.5281/zenodo.5084605) provides
fabricated source/target table pairs with ground-truth column mappings, across
sources (ChEMBL, OpenData, TPC-DI). This builds the Joinable scenario of each
source as a column-pair classification dataset: every (source_col, target_col)
pair is labelled match iff it appears in the ground-truth mapping, then
non-matches are subsampled to `NEG_PER_POS` per match and each dataset is capped
at `PER_DATASET_CAP` instances. Each instance carries the column NAME plus a few
sample VALUES, so renamed columns remain matchable by content.

Reads the downloaded zip (no full extraction) and writes one structured CSV
per dataset (label, source_col, source_values, target_col, target_values),
consumed by the ValentineSM task.

Usage:  python -m src.data_valentine --zip /tmp/valentine.zip --out data/schema_matching
"""
import argparse
import csv
import io
import json
import os
import random
import urllib.request
import zipfile

ZENODO_URL = ("https://zenodo.org/api/records/5084605/files/"
              "Valentine-datasets.zip/content")
SHORT = {'Joinable': 'Join'}
SOURCES = ['ChEMBL', 'OpenData', 'TPC-DI']
VARIANTS = ['Joinable']
SAMPLE_ROWS = 60          # rows scanned per CSV for sample values
N_VALS = 5                # sample values shown per column
PER_DATASET_CAP = 1200    # instances per dataset
NEG_PER_POS = 2           # non-match instances kept per match


def read_cols(zf, name):
    """Return {col: [sample values]} reading only the head of the CSV."""
    with zf.open(name) as fh:
        txt = io.TextIOWrapper(fh, encoding='utf-8', errors='replace')
        r = csv.reader(txt)
        try:
            header = next(r)
        except StopIteration:
            return {}
        vals = {c: [] for c in header}
        for i, row in enumerate(r):
            if i >= SAMPLE_ROWS:
                break
            for c, v in zip(header, row):
                v = (v or '').strip()
                if v and len(vals[c]) < N_VALS and v not in vals[c]:
                    vals[c].append(v)
        return vals


def _vals(v):
    return " | ".join(v[:N_VALS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default='/tmp/valentine.zip')
    ap.add_argument('--out', default='data/schema_matching')
    a = ap.parse_args()
    download(a.zip)
    build(a.zip, a.out)


def download(zip_path):
    """Fetch the Valentine benchmark zip from Zenodo (skip if present)."""
    if os.path.exists(zip_path) and os.path.getsize(zip_path) > 1_000_000:
        return
    os.makedirs(os.path.dirname(zip_path) or '.', exist_ok=True)
    print(f"downloading Valentine datasets (~602MB) -> {zip_path}", flush=True)
    urllib.request.urlretrieve(ZENODO_URL, zip_path)


def build(zip_path, out_dir):
    """Convert the Valentine zip into one structured CSV per dataset."""
    zf = zipfile.ZipFile(zip_path)
    names = [n for n in zf.namelist() if '__MACOSX' not in n]
    maps = [n for n in names if n.endswith('_mapping.json')]

    rng = random.Random(42)
    counts = {}
    for src in SOURCES:
        for var in VARIANTS:
            ds = f"{src}-{SHORT[var]}"
            folders = [m for m in maps if m.split('/')[1] == src and m.split('/')[2] == var]
            if not folders:
                continue
            inst = []
            for mp in folders:
                base = mp[:-len('_mapping.json')]
                scsv, tcsv = base + '_source.csv', base + '_target.csv'
                if scsv not in names or tcsv not in names:
                    continue
                try:
                    sv = read_cols(zf, scsv); tv = read_cols(zf, tcsv)
                    matches = json.loads(zf.read(mp))['matches']
                except Exception:
                    continue
                mset = {(m['source_column'], m['target_column']) for m in matches}
                scols, tcols = list(sv), list(tv)
                pos, neg = [], []
                for sc in scols:
                    for tc in tcols:
                        lab = 'match' if (sc, tc) in mset else 'non-match'
                        rec = {'label': lab, 'source_col': sc, 'source_values': _vals(sv[sc]),
                               'target_col': tc, 'target_values': _vals(tv[tc])}
                        (pos if lab == 'match' else neg).append(rec)
                rng.shuffle(neg)
                inst += pos + neg[:max(1, NEG_PER_POS * len(pos))]
            rng.shuffle(inst)
            inst = inst[:PER_DATASET_CAP]
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, f'{ds}.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['label', 'source_col', 'source_values', 'target_col', 'target_values'])
                w.writerows((x['label'], x['source_col'], x['source_values'],
                             x['target_col'], x['target_values']) for x in inst)
            counts[ds] = (len(inst), sum(1 for x in inst if x['label'] == 'match'))

    print(f"wrote {len(counts)} per-dataset CSVs -> {out_dir}")
    print(f"{'dataset':<22}{'n':>7}{'#match':>8}{'%match':>8}")
    for ds, (n, m) in sorted(counts.items()):
        print(f"{ds:<22}{n:>7}{m:>8}{100*m/max(1,n):>7.1f}%")


if __name__ == '__main__':
    main()
