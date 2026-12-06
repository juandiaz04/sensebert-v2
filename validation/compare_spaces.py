#!/usr/bin/env python3
"""
compare_spaces.py
===========================================================================
Does the SenseBERT concept space separate functional phenotypes better than simpler
representations of the same mutations? Every space is evaluated on the SAME mutations:
the ones with a literature-derived phenotype in valid_cluster.py's output
(is_described == True, label = described_effect). The phenotypes that valid_cluster.py
imputes to the other mutations are NOT used: they are propagated by k-NN inside the
concept space itself, so comparing spaces with them would be circular.

Spaces:
  - aux_3d          the 4 structural descriptors used as the 'recon' target
  - inputs          the tabular model inputs (3D descriptors, PTM distances, one-hot
                    domain / PTM type / localization, WT and MUT physical properties)
  - esm             the ESM-1v embedding (PCA to --esm-pcs components)
  - <NAME>:concepts the full concept vector of each model given with --predictions
  - <NAME>:free     only its free neurons (the ones not feeding the binary head)

Metrics, all on the described mutations (each space: StandardScaler + L2 normalization,
as in valid_cluster.py):
  - KMeans at each --k: ARI and NMI against the phenotype (mean over --seeds)
  - k-NN leave-one-out: phenotype of each mutation predicted from its --neighbors
    nearest described mutations (1/(1+d) weighted vote, as in valid_cluster.py);
    accuracy and macro-F1, also with neighbours restricted to OTHER proteins

Usage:
```
python validation/compare_spaces.py --labels results_validation/validation_results.csv \
    --predictions recon=results_recon/all_predictions_scores.pkl \
                  mlm=results_mlm/all_predictions_scores.pkl \
                  none=results_none/all_predictions_scores.pkl \
    --output results_compare/
```
The --predictions files are the all_predictions_scores.pkl written by
validation/valid_binary.py for each trained model.
"""
import argparse
import ast
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize

from sensebert.constants import AA_TO_IDX, PHYSICAL_PROPERTIES

AUX_3D_COLS = ["closeness_3d", "betweenness_3d", "salt_bridge_3d", "is_interface_3d"]
PTM_COLS = ["Distance_to_Nearest_PTM", "ptm_graph_dist_min", "ptm_graph_count_radius", "ptm_graph_density"]
CATEGORICAL_COLS = ["Domain_Affected", "Nearest_PTM", "Localization_Affected"]


def parse_vector(val):
    if isinstance(val, (list, np.ndarray)):
        return np.asarray(val, dtype=np.float32)
    val = str(val).strip()
    try:
        return np.asarray(ast.literal_eval(val), dtype=np.float32)
    except (ValueError, SyntaxError):
        return np.fromstring(val.strip("[]"), sep=" ", dtype=np.float32)


def numeric_block(df, cols):
    """Numeric columns with inf/NaN handled like the model does: a real value (NaN/inf
    imputed with the column mean of the real values) plus one flag per non-real state."""
    blocks = []
    for col in cols:
        if col not in df.columns:
            continue
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        real = np.isfinite(x)
        fill = x[real].mean() if real.any() else 0.0
        blocks.append(np.where(real, x, fill)[:, None])
        if (~real).any():
            blocks.append(np.isinf(x)[:, None].astype(float))
            blocks.append(np.isnan(x)[:, None].astype(float))
    return np.hstack(blocks) if blocks else np.zeros((len(df), 0))


def physical_block(df):
    props = np.asarray(PHYSICAL_PROPERTIES + [np.mean(PHYSICAL_PROPERTIES, axis=0).tolist()], dtype=float)
    wt = df["Nomenclature"].str[0].map(lambda a: AA_TO_IDX.get(a, 20)).to_numpy()
    mut = df["Nomenclature"].str[-1].map(lambda a: AA_TO_IDX.get(a, 20)).to_numpy()
    return np.hstack([props[wt], props[mut], props[mut] - props[wt]])


def build_spaces(base, predictions, binary_dim, esm_pcs):
    spaces = {"aux_3d": numeric_block(base, AUX_3D_COLS)}

    cat = [c for c in CATEGORICAL_COLS if c in base.columns]
    onehot = pd.get_dummies(base[cat].astype(str)).to_numpy(dtype=float) if cat else np.zeros((len(base), 0))
    spaces["inputs"] = np.hstack([numeric_block(base, AUX_3D_COLS + PTM_COLS), onehot, physical_block(base)])

    if "esm_embedding" in base.columns:
        esm = np.vstack(base["esm_embedding"].apply(parse_vector))
        n = min(esm_pcs, esm.shape[0] - 1, esm.shape[1])
        spaces["esm"] = PCA(n_components=n, random_state=0).fit_transform(StandardScaler().fit_transform(esm))

    for name, df in predictions.items():
        concepts = np.vstack(df["vector_conceptos"].apply(parse_vector))
        spaces[f"{name}:concepts"] = concepts
        if concepts.shape[1] > binary_dim:
            spaces[f"{name}:free"] = concepts[:, binary_dim:]
    return spaces


def prepare(X):
    X = StandardScaler().fit_transform(X)
    return normalize(np.nan_to_num(X), norm="l2", axis=1)


def knn_loo(X, labels, proteins, n_neighbors, other_protein_only):
    """Leave-one-out k-NN vote among the other described mutations."""
    k = min(len(X) - 1, n_neighbors * 4 if other_protein_only else n_neighbors) + 1
    dist, idx = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    preds = []
    for i in range(len(X)):
        keep = idx[i] != i
        if other_protein_only:
            keep &= proteins[idx[i]] != proteins[i]
        neigh, d = idx[i][keep][:n_neighbors], dist[i][keep][:n_neighbors]
        if len(neigh) == 0:
            preds.append(None)
            continue
        votes = {}
        for j, dj in zip(neigh, d):
            votes[labels[j]] = votes.get(labels[j], 0.0) + 1.0 / (1.0 + dj)
        preds.append(max(votes, key=votes.get))
    preds = np.array(preds, dtype=object)
    ok = preds != None  # noqa: E711 (element-wise comparison)
    if not ok.any():
        return np.nan, np.nan, 0
    return (accuracy_score(labels[ok], preds[ok].astype(str)),
            f1_score(labels[ok], preds[ok].astype(str), average="macro"), int(ok.sum()))


def main():
    parser = argparse.ArgumentParser(description="Compare how well several representations separate the literature phenotypes.")
    parser.add_argument("--labels", required=True, help="validation_results.csv from validation/valid_cluster.py")
    parser.add_argument("--predictions", nargs="+", required=True, metavar="NAME=PATH",
                        help="all_predictions_scores.pkl (validation/valid_binary.py) of each model, as name=path")
    parser.add_argument("--output", default="results_compare", help="Output directory")
    parser.add_argument("--keys", nargs="+", default=["Protein_ID", "Nomenclature"], help="Columns identifying a mutation in both files")
    parser.add_argument("--binary-dim", type=int, default=5, help="Concept neurons feeding the binary head (the rest are free)")
    parser.add_argument("--k", nargs="+", type=int, default=[4, 5, 6, 8, 10], help="KMeans numbers of clusters")
    parser.add_argument("--seeds", type=int, default=10, help="KMeans restarts with different seeds")
    parser.add_argument("--neighbors", type=int, default=15, help="Neighbours of the k-NN vote")
    parser.add_argument("--esm-pcs", type=int, default=32, help="PCA components of the ESM space")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    labels = pd.read_csv(args.labels)
    labels = labels[labels["is_described"].astype(str).str.lower() == "true"]
    labels = labels[labels["described_effect"].notna()][args.keys + ["described_effect"]].drop_duplicates(args.keys)
    print(f"Described mutations (ground truth): {len(labels)}")
    print(labels["described_effect"].value_counts().to_string())

    predictions = {}
    for spec in args.predictions:
        name, path = spec.split("=", 1)
        df = pd.read_pickle(path) if path.endswith(".pkl") else pd.read_csv(path)
        df = df.drop_duplicates(args.keys)
        predictions[name] = labels.merge(df, on=args.keys, how="inner")
        print(f"{name}: {len(predictions[name])} described mutations matched in {path}")

    # Every space on exactly the same mutations: the ones found in every predictions file
    common = None
    for df in predictions.values():
        k = set(map(tuple, df[args.keys].to_numpy()))
        common = k if common is None else common & k
    if not common:
        raise SystemExit("No described mutation is present in every --predictions file (check --keys).")
    for name, df in predictions.items():
        mask = [tuple(r) in common for r in df[args.keys].to_numpy()]
        predictions[name] = df[mask].sort_values(args.keys).reset_index(drop=True)
    base = next(iter(predictions.values()))
    y = base["described_effect"].astype(str).to_numpy()
    proteins = base[args.keys[0]].astype(str).to_numpy()
    print(f"Evaluated on {len(base)} mutations of {len(set(proteins))} proteins.\n")

    rows = []
    for space, X in build_spaces(base, predictions, args.binary_dim, args.esm_pcs).items():
        Xn = prepare(X)
        row = {"space": space, "dims": X.shape[1]}
        for k in args.k:
            if k >= len(Xn):
                continue
            aris, nmis = [], []
            for seed in range(args.seeds):
                clusters = KMeans(n_clusters=k, n_init=1, random_state=seed).fit_predict(Xn)
                aris.append(adjusted_rand_score(y, clusters))
                nmis.append(normalized_mutual_info_score(y, clusters))
            row[f"ARI_k{k}"], row[f"NMI_k{k}"] = np.mean(aris), np.mean(nmis)
        row["kNN_acc"], row["kNN_macroF1"], _ = knn_loo(Xn, y, proteins, args.neighbors, False)
        row["kNN_acc_otherProt"], row["kNN_macroF1_otherProt"], row["n_otherProt"] = knn_loo(Xn, y, proteins, args.neighbors, True)
        rows.append(row)

    table = pd.DataFrame(rows)
    out_csv = os.path.join(args.output, "space_comparison.csv")
    table.to_csv(out_csv, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
