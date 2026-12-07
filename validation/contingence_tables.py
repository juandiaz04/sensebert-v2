#!/usr/bin/env python3
"""
contingence_tables.py
===========================================================================
Contingency tables (cluster vs. predicted effect) and ARI/NMI metrics for the
validation results of valid_cluster.py, at several proximity-score thresholds.
Usage:
```
python validation/contingence_tables.py --input <VALIDATION_RESULTS_CSV> [--output <OUTPUT_DIR>] [--cluster-cols cluster_k2 cluster_k3 ...]
```
Cluster columns are detected by name ("cluster" in the name, or k2 / k_2 / K3, ...);
pass --cluster-cols to choose them explicitly. The described-only tables (labels from
the literature, not imputed by k-NN) are the non-circular validation and do not depend
on the threshold.
"""
import argparse
import os
import re
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def main():
    parser = argparse.ArgumentParser(description="Contingency tables and ARI/NMI metrics for cluster validation results.")
    parser.add_argument("--input", required=True, help="validation_results.csv produced by valid_cluster.py")
    parser.add_argument("--output", default=None, help="Output directory (default: the input file's directory)")
    parser.add_argument("--cluster-cols", nargs="+", default=None,
                        help="Cluster assignment columns (default: auto-detected by name)")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                        help="Proximity-score thresholds for the k-NN imputed mutations")
    args = parser.parse_args()

    OUTPUT_DIR = args.output or os.path.dirname(os.path.abspath(args.input))
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(args.input, low_memory=False)
    # Robust to "True"/"False" read as strings
    df["is_described"] = df["is_described"].astype(str).str.strip().str.lower().isin(["true", "1"])

    if args.cluster_cols:
        missing = [c for c in args.cluster_cols if c not in df.columns]
        if missing:
            sys.exit(f"Columns not found in {args.input}: {missing}\nAvailable: {list(df.columns)}")
        cluster_cols = args.cluster_cols
    else:
        cluster_cols = sorted(c for c in df.columns
                              if "cluster" in c.lower() or re.fullmatch(r"k_?\d+", c, re.IGNORECASE))
    if not cluster_cols:
        sys.exit("No cluster columns found (no column name contains 'cluster' or looks like k2/k_2), "
                 "so there is nothing to tabulate.\n"
                 f"Columns in {args.input}: {list(df.columns)}\n"
                 "Pass them explicitly with --cluster-cols.")
    print(f"Cluster columns: {cluster_cols}")
    print(f"Output directory: {os.path.abspath(OUTPUT_DIR)}")

    # Described only: literature labels, independent of the concept space (non-circular)
    df_desc = df[df["is_described"] & df["described_effect"].notna()]
    print(f"\nDescribed mutations: {len(df_desc)} | classes: {df_desc['described_effect'].value_counts().to_dict()}")
    if len(df_desc) > 0:
        desc_counts, desc_normalized, desc_metrics = [], [], []
        for col in cluster_cols:
            # 1. Recuentos absolutos
            ct = pd.crosstab(df_desc[col], df_desc["described_effect"], rownames=["Cluster_ID"],
                             colnames=["Described_Effect"], margins=True, margins_name="Total").reset_index()
            ct.insert(0, "K_Resolution", col)
            desc_counts.append(ct)

            # 2. Normalizada por columna (fracción de cada clase que cae en cada cluster)
            ct_col = pd.crosstab(df_desc[col], df_desc["described_effect"], rownames=["Cluster_ID"],
                                 colnames=["Described_Effect"], normalize="columns",
                                 margins=True, margins_name="Total").round(4).reset_index()
            ct_col.insert(0, "K_Resolution", col)
            desc_normalized.append(ct_col)

            # 3. ARI / NMI
            if df_desc[col].nunique() > 1:
                desc_metrics.append({
                    "Cluster_Column": col,
                    "Described_Samples": len(df_desc),
                    "ARI": float(adjusted_rand_score(df_desc["described_effect"], df_desc[col])),
                    "NMI": float(normalized_mutual_info_score(df_desc["described_effect"], df_desc[col])),
                })

        outputs = [
            ("Contingency_described_only_counts.csv", desc_counts, "Tablas de recuento (solo descritas)"),
            ("Contingency_described_only_by_column.csv", desc_normalized, "Tablas normalizadas (solo descritas)"),
        ]
        for fname, tables, label in outputs:
            path = os.path.join(OUTPUT_DIR, fname)
            pd.concat(tables, ignore_index=True).to_csv(path, index=False)
            print(f"{label} guardadas en: {path}")
        if desc_metrics:
            path = os.path.join(OUTPUT_DIR, "clustering_metrics_described_only.csv")
            pd.DataFrame(desc_metrics).to_csv(path, index=False)
            print(f"Métricas ARI/NMI (solo descritas) guardadas en: {path}")

    for threshold in args.thresholds:
        df_filtered = df[df["is_described"] | (df["score_by_proximity"] >= threshold)]
        print(f"\n{'='*50}\nThreshold: {threshold} | Muestras retenidas: {len(df_filtered)}")

        all_counts = []
        all_normalized = []
        metrics_list = []

        for col in cluster_cols:
            # 1. Tabla de recuentos absolutos
            ct_counts = pd.crosstab(
                df_filtered[col],
                df_filtered["predicted_effect"],
                rownames=["Cluster_ID"],
                colnames=["Predicted_Effect"],
                margins=True,
                margins_name="Total"
            ).reset_index()
            ct_counts.insert(0, "K_Resolution", col)
            all_counts.append(ct_counts)

            # 2. Tabla normalizada por columna
            ct_col = pd.crosstab(
                df_filtered[col],
                df_filtered["predicted_effect"],
                rownames=["Cluster_ID"],
                colnames=["Predicted_Effect"],
                normalize="columns",
                margins=True,
                margins_name="Total"
            ).round(4).reset_index()
            ct_col.insert(0, "K_Resolution", col)
            all_normalized.append(ct_col)

            # 3. Métricas ARI y NMI
            if df_filtered[col].nunique() > 1:
                ari = adjusted_rand_score(df_filtered["predicted_effect"], df_filtered[col])
                nmi = normalized_mutual_info_score(df_filtered["predicted_effect"], df_filtered[col])

                desc_df = df_filtered[df_filtered["is_described"] & df_filtered["described_effect"].notna()]
                ari_desc = adjusted_rand_score(desc_df["described_effect"], desc_df[col]) if len(desc_df) > 0 else np.nan
                nmi_desc = normalized_mutual_info_score(desc_df["described_effect"], desc_df[col]) if len(desc_df) > 0 else np.nan

                metrics_list.append({
                    "Threshold": threshold,
                    "Cluster_Column": col,
                    "Samples_Evaluated": len(df_filtered),
                    "Described_Samples": len(desc_df),
                    "ARI_Total": float(ari),
                    "NMI_Total": float(nmi),
                    "ARI_Described_Only": float(ari_desc),
                    "NMI_Described_Only": float(nmi_desc)
                })

        # Guardar todos los K concatenados por threshold
        th_suffix = f"th_{int(threshold * 100)}"

        if all_counts:
            counts_csv = os.path.join(OUTPUT_DIR, f"Contingency_all_K_counts_{th_suffix}.csv")
            pd.concat(all_counts, ignore_index=True).to_csv(counts_csv, index=False)
            print(f"Tablas de recuento (todos los K) guardadas en: {counts_csv}")

        if all_normalized:
            norm_csv = os.path.join(OUTPUT_DIR, f"Contingency_all_K_by_column_{th_suffix}.csv")
            pd.concat(all_normalized, ignore_index=True).to_csv(norm_csv, index=False)
            print(f"Tablas normalizadas (todos los K) guardadas en: {norm_csv}")

        if metrics_list:
            metrics_csv = os.path.join(OUTPUT_DIR, f"clustering_metrics_{th_suffix}.csv")
            pd.DataFrame(metrics_list).to_csv(metrics_csv, index=False)
            print(f"Métricas ARI/NMI guardadas en: {metrics_csv}")


if __name__ == "__main__":
    main()
