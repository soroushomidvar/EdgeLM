"""Download all task data into data/<task>/.

  data/data_imputation/   splice.csv, diabetes_pima.csv, balance_scale.csv
  data/error_detection/   {hospital,flights,beers}/{dirty,clean}.csv
  data/entity_matching/   <dataset>/{tableA,tableB,pairs}.csv
  data/schema_matching/   <dataset>.csv
  data/anomaly_detection/ <dataset>.csv

Idempotent: skips files that already exist (use --force to refetch).
"""
import argparse
import io
import os
import urllib.request

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAHA_BASE = "https://raw.githubusercontent.com/BigDaMa/raha/master/datasets"
PIMA_URL = "https://www.openml.org/data/get_csv/37/dataset_37_diabetes.arff"


def _get(url: str) -> bytes:
    print(f"  GET {url}")
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def _exists(path: str, force: bool) -> bool:
    if os.path.exists(path) and not force:
        print(f"  [skip] {os.path.relpath(path, ROOT)} exists")
        return True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return False


def fetch_imputation(force: bool) -> None:
    print("== imputation (PairImpute) ==")
    out = os.path.join(ROOT, "data", "data_imputation")
    dst = os.path.join(out, "diabetes_pima.csv")
    if not _exists(dst, force):
        df = pd.read_csv(io.BytesIO(_get(PIMA_URL)))
        df.to_csv(dst, index=False)
        print("  [ok] diabetes_pima.csv")


# OpenML classification datasets used as categorical imputation (mask the class
# label). (openml name, version, target rename, label remap, drop cols, file)
OPENML_IMPUTE = [
    ("splice", 1, "splice_junction", {"N": "neither", "IE": "intron-exon", "EI": "exon-intron"}, [], "splice.csv"),
    ("balance-scale", 1, "balance", {"L": "left", "B": "balanced", "R": "right"}, [], "balance_scale.csv"),
]
IMPUTE_CAP = 2500


def fetch_imputation_categorical(force: bool) -> None:
    print("== imputation (categorical-target, OpenML) ==")
    out = os.path.join(ROOT, "data", "data_imputation")
    os.makedirs(out, exist_ok=True)
    if all(os.path.exists(os.path.join(out, f[5])) and not force for f in OPENML_IMPUTE):
        return
    from sklearn.datasets import fetch_openml

    def strat_cap(df, tgt, cap):
        if len(df) <= cap:
            return df
        frac = cap / len(df)
        parts = [g.sample(n=max(1, int(round(len(g) * frac))), random_state=42)
                 for _, g in df.groupby(tgt)]
        return pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)

    for name, ver, tgt, remap, drop, outf in OPENML_IMPUTE:
        dst = os.path.join(out, outf)
        if _exists(dst, force):
            continue
        d = fetch_openml(name=name, version=ver, as_frame=True)
        X = d.data.drop(columns=[c for c in drop if c in d.data.columns])
        y = d.target.astype(str)
        if remap:
            y = y.map(lambda v: remap.get(v, v))
        df = X.copy(); df[tgt] = y.values
        df = strat_cap(df.dropna(subset=[tgt]).reset_index(drop=True), tgt, IMPUTE_CAP)
        df.to_csv(dst, index=False)
        print(f"  [ok] {outf} ({len(df)} rows, target={tgt})")


def fetch_valentine(force: bool) -> None:
    print("== schema_matching (Valentine) ==")
    out_dir = os.path.join(ROOT, "data", "schema_matching")
    if os.path.exists(os.path.join(out_dir, "ChEMBL-Join.csv")) and not force:
        print("  [skip] data/schema_matching/*.csv exists")
        return
    from src import data_valentine
    zip_path = os.path.join(out_dir, "Valentine-datasets.zip")
    data_valentine.download(zip_path)
    data_valentine.build(zip_path, out_dir)


def fetch_anomaly(force: bool) -> None:
    print("== anomaly_detection (KDDCup99) ==")
    from src import data_extra_tasks
    anom_dir = os.path.join(ROOT, "data", "anomaly_detection")
    have = all(os.path.exists(os.path.join(anom_dir, f"{ds}.csv"))
               for ds in ("KDD-DoS", "KDD-Probe", "KDD-RareAttack"))
    if force or not have:
        data_extra_tasks.build_anomaly(anom_dir)


def fetch_error_detection(force: bool) -> None:
    print("== error_detection (CellED, Raha) ==")
    for ds in ("hospital", "flights", "beers"):
        for f in ("dirty.csv", "clean.csv"):
            dst = os.path.join(ROOT, "data", "error_detection", ds, f)
            if _exists(dst, force):
                continue
            with open(dst, "wb") as fh:
                fh.write(_get(f"{RAHA_BASE}/{ds}/{f}"))
            print(f"  [ok] {ds}/{f}")


def fetch_entity_matching(force: bool) -> None:
    print("== entity_matching (structured DeepMatcher tableA/tableB/pairs) ==")
    out = os.path.join(ROOT, "data", "entity_matching")
    if os.path.isdir(os.path.join(out, "Amazon-Google")) and not force:
        print("  [skip] data/entity_matching/* exists")
        return
    from src import data_entity_matching
    data_entity_matching.build(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="refetch even if present")
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["imputation", "error_detection", "entity", "valentine", "anomaly"],
                    help="restrict to these groups")
    a = ap.parse_args()
    groups = a.only or ["imputation", "error_detection", "entity", "valentine", "anomaly"]
    if "imputation" in groups:
        fetch_imputation(a.force)
        fetch_imputation_categorical(a.force)
    if "error_detection" in groups:
        fetch_error_detection(a.force)
    if "entity" in groups:
        fetch_entity_matching(a.force)
    if "valentine" in groups:             # schema_matching
        fetch_valentine(a.force)
    if "anomaly" in groups:
        fetch_anomaly(a.force)
    print("Done.")


if __name__ == "__main__":
    main()
