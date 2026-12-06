#!/usr/bin/env python3
"""
contingence_tables.py
===========================================================================
Contingency tables (cluster vs. predicted effect) and ARI/NMI metrics for the
validation results of valid_cluster.py, at several proximity-score thresholds.
Usage:
```
python validation/contingence_tables.py --input <VALIDATION_RESULTS_CSV> [--output <OUTPUT_DIR>]
```
"""
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def main():
    parser = argparse.ArgumentParser(description="Contingency tables and ARI/NMI metrics for cluster validation results.")
    parser.add_argument("--input", required=True, help="validation_results.csv produced by valid_cluster.py")
    parser.add_argument("--output", default=None, help="Output directory (default: the input file's directory)")
    args = parser.parse_args()

    OUTPUT_DIR = args.output or os.path.dirname(os.path.abspath(args.input))
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(args.input)
    cluster_cols = sorted([c for c in df.columns if 'cluster' in c.lower()])

    for threshold in [0.5, 0.6, 0.7, 0.8, 0.9, 1]:
        df_filtered = df[(df["is_described"] == True) | (df["score_by_proximity"] >= threshold)]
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

                desc_df = df_filtered[df_filtered["is_described"] == True]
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
