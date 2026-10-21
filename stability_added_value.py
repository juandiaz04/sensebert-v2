#!/usr/bin/env python3
"""
stability_added_value.py
===========================================================================
Cheap test of whether structural stability (FoldX ddG) adds information about
pathogenicity ON TOP OF ESM, before deciding to make it a SenseBERT input
(e.g. via RaSP). Two steps:

1) select: pick a manageable, diverse subset of proteins to run FoldX on
   (proteins with both benign and pathogenic variants, no giants), printed as
   a list ready for foldx_features.py --proteins.

2) evaluate: on the variants with a FoldX value, grouped cross-validation (whole
   proteins -- or homology clusters, if protein_clusters_id<NN>.csv exists -- per
   fold, so no protein is in train and test at once) comparing:
     - ESM only            (esm_score_raw)
     - FoldX only          (foldx_total_energy)
     - ESM + FoldX
   with a logistic regression (linear) and a gradient-boosting model (captures the
   non-linear ddG effect: strong destabilisation matters, stabilisation barely).
   Reports AUC per fold and the per-fold GAIN of ESM+FoldX over ESM only: if the
   gain is within the fold-to-fold noise, stability is not worth adding.

Usage:
```
python stability_added_value.py select --dataset dataset_final.pkl.gz --n-proteins 250
python foldx_features.py --dataset dataset_final.pkl.gz --output foldx_subset.csv \
    --merged-output dataset_foldx_subset.pkl.gz --foldx-bin <foldx> --num-runs 1 \
    --protein-workers 8 --proteins <list printed by select>
python stability_added_value.py evaluate --dataset dataset_foldx_subset.pkl.gz
```
"""

import argparse
import glob
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ESM_COL = "esm_score_raw"
DDG_COL = "foldx_total_energy"


def select_proteins(args):
    df = pd.read_pickle(args.dataset)
    per_prot = df.groupby("Protein_ID")["Effect"].agg(n="size", n_path="sum")
    per_prot["n_benign"] = per_prot["n"] - per_prot["n_path"]
    # Both classes present (within-protein signal), and no giants (FoldX time grows with variants)
    eligible = per_prot[(per_prot["n_path"] >= args.min_per_class) & (per_prot["n_benign"] >= args.min_per_class)
                        & (per_prot["n"] <= args.max_variants)]
    if len(eligible) == 0:
        print("No eligible proteins with these limits -- relax --min-per-class / --max-variants.")
        sys.exit(1)
    chosen = eligible.sample(n=min(args.n_proteins, len(eligible)), random_state=args.seed)
    print(f"Eligible proteins: {len(eligible)} | chosen: {len(chosen)} | variants: {int(chosen['n'].sum())} "
          f"({int(chosen['n_path'].sum())} pathogenic, {int(chosen['n_benign'].sum())} benign)")
    print("\nPass this to foldx_features.py --proteins:\n")
    print(" ".join(chosen.index))


def cluster_groups(df, min_seq_id):
    """Homology clusters from the cache written by split.py / train.py, else the protein itself."""
    path = f"protein_clusters_id{round(min_seq_id * 100)}.csv"
    if glob.glob(path):
        cmap = pd.read_csv(path)
        mapping = dict(zip(cmap["Protein_ID"], cmap["Cluster_ID"]))
        groups = df["Protein_ID"].map(mapping).fillna(df["Protein_ID"])
        print(f"Grouping folds by homology cluster ({path}): {groups.nunique()} groups")
        return groups
    print(f"No {path} found: grouping folds by protein ({df['Protein_ID'].nunique()} groups)")
    return df["Protein_ID"]


def evaluate(args):
    df = pd.read_pickle(args.dataset)
    for col in (ESM_COL, DDG_COL):
        if col not in df.columns:
            print(f"Column '{col}' not in the dataset (run foldx_features.py --merged-output first).")
            sys.exit(1)
    df = df.dropna(subset=[ESM_COL, DDG_COL, "Effect"]).reset_index(drop=True)
    y = df["Effect"].astype(int).to_numpy()
    groups = cluster_groups(df, args.min_seq_id).to_numpy()
    print(f"Variants with ESM + FoldX: {len(df)} | proteins: {df['Protein_ID'].nunique()} | "
          f"pathogenic {y.mean():.1%}")

    # Raw descriptive check: Spearman-like view via AUC of each single score
    print(f"\nSingle-score AUC on all rows (no fitting): ESM {roc_auc_score(y, -df[ESM_COL]):.3f} | "
          f"FoldX ddG {roc_auc_score(y, df[DDG_COL]):.3f}  (higher ddG = more destabilising)")

    feature_sets = {"ESM": [ESM_COL], "FoldX": [DDG_COL], "ESM+FoldX": [ESM_COL, DDG_COL]}
    models = {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "boosting": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=args.seed),
    }

    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds = list(cv.split(df, y, groups))
    results = []
    for model_name, make_model in models.items():
        for fold, (tr, te) in enumerate(folds, 1):
            if len(set(y[te])) < 2:
                continue
            for fs_name, cols in feature_sets.items():
                model = make_model().fit(df.loc[tr, cols], y[tr])
                auc = roc_auc_score(y[te], model.predict_proba(df.loc[te, cols])[:, 1])
                results.append({"model": model_name, "fold": fold, "features": fs_name, "auc": auc})

    res = pd.DataFrame(results)
    table = res.pivot_table(index=["model", "fold"], columns="features", values="auc")
    table["gain"] = table["ESM+FoldX"] - table["ESM"]
    print("\nAUC per fold (test folds never share proteins / clusters with training):")
    print(table.round(3).to_string())

    print("\nSummary (mean ± sd over folds):")
    for model_name in models:
        t = table.loc[model_name]
        print(f"  {model_name:9s} ESM {t['ESM'].mean():.3f} ± {t['ESM'].std():.3f} | "
              f"FoldX {t['FoldX'].mean():.3f} ± {t['FoldX'].std():.3f} | "
              f"ESM+FoldX {t['ESM+FoldX'].mean():.3f} ± {t['ESM+FoldX'].std():.3f} | "
              f"GAIN {t['gain'].mean():+.3f} ± {t['gain'].std():.3f} "
              f"(positive in {int((t['gain'] > 0).sum())}/{len(t)} folds)")
    print("\nReading: a gain consistently > 0 across folds and clearly larger than its sd means "
          "stability adds information beyond ESM; a gain around 0 means ESM already captures it.")
    if args.output:
        res.to_csv(args.output, index=False)
        print(f"Saved: {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Does FoldX stability add information beyond ESM?")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("select", help="Pick a diverse protein subset to run FoldX on")
    s.add_argument("--dataset", required=True)
    s.add_argument("--n-proteins", type=int, default=250)
    s.add_argument("--min-per-class", type=int, default=3, help="Minimum benign AND pathogenic variants per protein")
    s.add_argument("--max-variants", type=int, default=300, help="Skip proteins with more variants than this")
    s.add_argument("--seed", type=int, default=42)

    e = sub.add_parser("evaluate", help="Grouped CV: ESM vs ESM+FoldX")
    e.add_argument("--dataset", required=True, help="Pickle with esm_score_raw and the merged foldx_* columns")
    e.add_argument("--folds", type=int, default=5)
    e.add_argument("--min-seq-id", type=float, default=0.3, help="Identity of the homology cluster cache to group by")
    e.add_argument("--output", default="stability_added_value.csv")
    e.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    select_proteins(args) if args.command == "select" else evaluate(args)


if __name__ == "__main__":
    main()
