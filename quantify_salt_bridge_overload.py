#!/usr/bin/env python3
"""
quantify_salt_bridge_overload.py
===========================================================================
Read-only diagnostic: quantifies how many rows/proteins in a training pickle
are affected by create_dataset.py's `salt_bridge_3d` overload -- for proteins
processed via the "complex" structural tier (a real PDB complex was found and
passed identity validation), `salt_bridge_3d` actually stores `is_interface`
instead of a real salt-bridge indicator (create_dataset.py:756).

`usa_interfaz` itself isn't persisted per-row, so this uses a conservative
proxy: `is_interface_3d == 1` PROVES complex-tier (the monomer tier hardcodes
is_interface_3d to 0, so it can never be 1 there). Once a protein has at
least one such row, ALL of its rows are affected (the tier is chosen once per
protein, not per row) -- so this groups by Protein_ID first.

This is a LOWER BOUND: a complex-tier protein whose sampled mutations all
happen to land off-interface (is_interface_3d==0 everywhere) is invisible to
this proxy and undercounted.

Usage:
```
python quantify_salt_bridge_overload.py --dataset input_modelo_foldx_update.pkl.gz
```
"""

import argparse

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Training PKL/CSV with Protein_ID, salt_bridge_3d, is_interface_3d")
    parser.add_argument("--top-n", type=int, default=20, help="How many top affected proteins to print (default: 20)")
    args = parser.parse_args()

    df = pd.read_pickle(args.dataset) if args.dataset.endswith((".pkl", ".pkl.gz", ".gz")) else pd.read_csv(args.dataset)

    for col in ("Protein_ID", "salt_bridge_3d", "is_interface_3d"):
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in {args.dataset}. Columns present: {list(df.columns)}")

    affected_proteins = set(df.loc[df["is_interface_3d"] == 1, "Protein_ID"].unique())
    affected_mask = df["Protein_ID"].isin(affected_proteins)
    n_affected_rows = int(affected_mask.sum())
    n_total_rows = len(df)
    n_affected_proteins = len(affected_proteins)
    n_total_proteins = df["Protein_ID"].nunique()

    print("=" * 70)
    print("salt_bridge_3d / is_interface_3d overload -- lower-bound quantification")
    print("=" * 70)
    print(f"Proteins with >=1 row where is_interface_3d==1 (proven complex-tier): "
          f"{n_affected_proteins} / {n_total_proteins} ({100 * n_affected_proteins / n_total_proteins:.2f}%)")
    print(f"Rows belonging to those proteins (salt_bridge_3d is really is_interface there): "
          f"{n_affected_rows} / {n_total_rows} ({100 * n_affected_rows / n_total_rows:.2f}%)")
    print("(Lower bound: a complex-tier protein whose sampled mutations all happen to")
    print(" land off-interface is invisible to this proxy and undercounted here.)")

    print(f"\nTop {args.top_n} most-affected proteins by row count:")
    counts = df.loc[affected_mask, "Protein_ID"].value_counts().head(args.top_n)
    print(counts.to_string())


if __name__ == "__main__":
    main()
