#!/usr/bin/env python3
"""
refresh_3d_columns.py
===========================================================================
Recomputes ONLY the per-residue 3D columns (closeness_3d, betweenness_3d,
salt_bridge_3d, is_interface_3d) of an existing training pickle, after a change
to the contact-graph rule (create_dataset.residue_node_coord /
is_sequence_neighbor / constants.json thresholds), without rerunning
create_dataset.py's ESM stage.

Each protein keeps its 'structure_source' (choose_structure only depends on
WT residue matches, not on contacts): the structure is rebuilt with
create_dataset.load_structure and every row gets residue_3d_values, i.e. the
exact functions and rules create_dataset.py uses, so the result is identical
to a full regeneration.

If a protein's structure cannot be fetched now (network error), its rows keep
their previous values and the protein is listed at the end; rerun with
--proteins on the output pickle to retry only those.

Usage:
```
python refresh_3d_columns.py --dataset dataset_final.pkl --output dataset_final_sc_com.pkl --protein-workers 8
```
"""

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from sensebert.create_dataset import load_structure
from sensebert.foldx_features import structure_source_of
from sensebert.protein_graph import residue_3d_values

COLS_3D = ["closeness_3d", "betweenness_3d", "salt_bridge_3d", "is_interface_3d"]


def refresh_protein(protein_id, structure_source, rows, offset_idx):
    """New 3D values {row_index: {col: value}} for one protein's rows, or None if its
    structure could not be rebuilt (rows are then left untouched)."""
    struct_map, uses_interface = load_structure(protein_id, structure_source)
    if struct_map is None:
        return None
    values = {}
    for idx, m_str in rows:
        num_match = re.search(r"\d+", m_str)
        if not num_match:
            continue
        pos = int(num_match.group()) - offset_idx
        values[idx] = residue_3d_values(struct_map, uses_interface, pos, m_str[0])
    return values


def main():
    parser = argparse.ArgumentParser(description="Recompute the *_3d columns of a training pickle with the current contact-graph rule")
    parser.add_argument("--dataset", required=True, help="Training PKL with Protein_ID and structure_source (create_dataset.py)")
    parser.add_argument("--output", required=True, help="Output PKL (may be the same path as --dataset to overwrite it)")
    parser.add_argument("--proteins", nargs="*", default=None, help="Restrict to these Protein_IDs (default: all with a structure)")
    parser.add_argument("--mutation-col", default="Nomenclature", help="Mutation column name (same as create_dataset.py)")
    parser.add_argument("--offset-idx", type=int, default=0, help="Position offset (same as create_dataset.py)")
    parser.add_argument("--protein-workers", type=int, default=4, help="Proteins processed concurrently (network-bound; default: 4)")
    args = parser.parse_args()

    df = pd.read_pickle(args.dataset)
    missing = [c for c in ["Protein_ID", "structure_source", args.mutation_col] + COLS_3D if c not in df.columns]
    if missing:
        print(f"❌ The dataset lacks column(s) {missing}: regenerate it with create_dataset.py first.")
        sys.exit(1)

    sources = {pid: structure_source_of(g) for pid, g in df.groupby("Protein_ID")}
    protein_ids = args.proteins if args.proteins else sorted(sources)
    # No structure_source = no structure at all: the 3D columns are already NaN and stay so
    protein_ids = [p for p in protein_ids if isinstance(sources.get(p), str)]
    rows_by_protein = {
        pid: [(idx, str(m).strip()) for idx, m in g[args.mutation_col].items()]
        for pid, g in df[df["Protein_ID"].isin(protein_ids)].groupby("Protein_ID")
    }
    print(f"Refreshing {', '.join(COLS_3D)} for {len(protein_ids)} protein(s) "
          f"with {args.protein_workers} worker(s).")

    before = df[COLS_3D].copy()
    failed = []
    with ThreadPoolExecutor(max_workers=args.protein_workers) as executor:
        futures = {
            executor.submit(refresh_protein, pid, sources[pid], rows_by_protein.get(pid, []), args.offset_idx): pid
            for pid in protein_ids
        }
        for i, future in enumerate(as_completed(futures), 1):
            pid = futures[future]
            try:
                values = future.result()
            except Exception as e:
                values, err = None, e
            else:
                err = None
            if values is None:
                failed.append(pid)
                print(f"[{i}/{len(protein_ids)}] {pid}: structure not rebuilt ({err or 'fetch failed'}) -- old values kept")
                continue
            for idx, vals in values.items():
                for col, val in vals.items():
                    df.at[idx, col] = val
            print(f"[{i}/{len(protein_ids)}] {pid} ({sources[pid]}): {len(values)} row(s)")

    for col in COLS_3D:
        df[col] = pd.to_numeric(df[col], errors="coerce")  # same dtype handling as create_dataset.py
        changed = ~np.isclose(before[col].astype(float), df[col], equal_nan=True)
        print(f"  {col}: {int(changed.sum())} / {len(df)} row(s) changed")

    df.to_pickle(args.output)  # DataFrame.attrs (ESM metadata) are kept
    print(f"\nSaved {args.output}")
    if failed:
        print(f"⚠️ {len(failed)} protein(s) kept their OLD 3D values (structure fetch failed). Retry with:\n"
              f"python refresh_3d_columns.py --dataset {args.output} --output {args.output} --proteins {' '.join(failed)}")


if __name__ == "__main__":
    main()
