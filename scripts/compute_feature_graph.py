#!/usr/bin/env python3
"""
compute_feature_graph.py
===========================================================================
Batch driver for ptm_graph_features.py: scans every protein in a training
pickle, computes graph-based PTM proximity features (hop-distance to nearest
PTM, count of PTMs within a radius, and a smooth density score) for every
residue position actually mutated in that protein, and optionally merges the
result back into the training pickle as new columns.

Mirrors foldx_features.py's workflow on purpose (incremental/resumable CSV,
per-protein work directory cleanup, protein-level concurrency) -- this is a
much cheaper scan than FoldX (a structure fetch + graph BFS, no physics-based
optimization runs), so it does not need FoldX's mutation-chunk-level
parallelism, but the resumability and disk-cleanup shape is identical.

Does NOT touch ESM embeddings or FoldX ddG columns -- it only adds new
ptm_graph_* columns via a left join on (Protein_ID, Residue_Position).

Usage:
```
python compute_feature_graph.py --dataset dataset.pkl \
    --output ptm_graph.csv --merged-output dataset_final.pkl \
    --protein-workers 8 --radius 5
```
"""

import argparse
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from sensebert.ptm_graph_features import get_protein_ptm_graph_features
from sensebert.foldx_features import LEGACY_SOURCE, structure_source_of


def process_protein_ptm(protein_id: str, residue_positions, base_work_dir: Path, radius: int, keep_pdbs: bool = False,
                        structure_source=LEGACY_SOURCE) -> pd.DataFrame:
    protein_work_dir = base_work_dir / protein_id
    # Same rationale as foldx_features.py's process_protein: always start from a
    # clean directory so a crashed prior attempt can't leave stale files behind.
    shutil.rmtree(protein_work_dir, ignore_errors=True)
    protein_work_dir.mkdir(parents=True, exist_ok=True)

    try:
        features = get_protein_ptm_graph_features(protein_id, protein_work_dir, radius=radius,
                                                  structure_source=structure_source)
    finally:
        if not keep_pdbs:
            shutil.rmtree(protein_work_dir, ignore_errors=True)

    if features is None:
        # No valid structure / PTM placement: "unknown", left as NaN at merge time.
        # A genuinely PTM-free protein does NOT land here -- it comes back with
        # (inf, 0, 0) for every residue and is written out below.
        print(f"  [{protein_id}] no valid structure and/or PTM placement -- skipping (NaN = unknown at merge time)")
        return pd.DataFrame()
    if not features:
        print(f"  [{protein_id}] structure has no modeled residues to score")
        return pd.DataFrame()

    rows = []
    for pos in residue_positions:
        vals = features.get(int(pos))
        if vals is None:
            continue
        min_dist, count_radius, density = vals
        rows.append({
            "Protein_ID": protein_id,
            "Residue_Position": int(pos),
            "ptm_graph_dist_min": min_dist,
            "ptm_graph_count_radius": count_radius,
            "ptm_graph_density": density,
        })
    return pd.DataFrame(rows)


def merge_ptm_graph_features(df: pd.DataFrame, ptm_df: pd.DataFrame, output_path: str, downcast_float32: bool = True) -> pd.DataFrame:
    """Left-joins the new columns onto the full training DataFrame by
    (Protein_ID, Residue_Position) -- every mutation row is kept. Values follow a
    three-state convention that SenseBERT.forward turns into indicator flags:
      - finite: real graph-hop features;
      - ptm_graph_dist_min = inf (count = density = 0): valid structure, NO PTM
        reachable (protein without PTM sites, or none in the residue's component);
      - NaN in all three: unknown (no valid structure / PTM placement, residue not
        modeled, or protein not yet scanned).
    NaNs are expected here: utils.clean_null_values exempts these columns from its
    dropna, the same way it exempts the sparse foldx_* columns.
    """
    ptm_df = ptm_df.drop_duplicates(subset=["Protein_ID", "Residue_Position"])
    merged = df.merge(ptm_df, on=["Protein_ID", "Residue_Position"], how="left")
    merged.attrs = dict(df.attrs)  # keep the dataset metadata (e.g. attrs["esm"] from create_dataset.py)

    n_matched = merged["ptm_graph_dist_min"].notna().sum()
    n_no_ptm = np.isinf(merged["ptm_graph_dist_min"].to_numpy(dtype=float)).sum()

    new_cols = ["ptm_graph_dist_min", "ptm_graph_count_radius", "ptm_graph_density"]
    if downcast_float32:
        merged[new_cols] = merged[new_cols].astype("float32")

    merged.to_pickle(output_path)

    print(f"\nMerged into training pickle: {n_matched} / {len(df)} rows have a known PTM-graph value "
          f"({n_no_ptm} of them 'no PTM reachable'); {len(df) - n_matched} rows are unknown (NaN).")
    print(f"New columns ({'float32' if downcast_float32 else 'float64'}): {new_cols}")
    print(f"Saved: {output_path}" + (" (compressed)" if str(output_path).endswith((".gz", ".bz2", ".xz", ".zip")) else " (uncompressed -- name it .pkl.gz to shrink it)"))
    return merged


def main():
    parser = argparse.ArgumentParser(description="Graph-based PTM proximity feature scan over a full training dataset")
    parser.add_argument("--dataset", required=True, help="Training PKL with columns Protein_ID, Residue_Position")
    parser.add_argument("--output", required=True, help="Output CSV path for the raw scan results -- written incrementally, one protein at a time, and used to RESUME: proteins already present here are skipped on a re-run")
    parser.add_argument("--merged-output", default=None, help="If set, also left-merge the new columns onto --dataset (by Protein_ID+Residue_Position) and save the updated training pickle here, once scanning finishes")
    parser.add_argument("--work-dir", default="ptm_graph_work", help="Scratch directory (one subfolder per protein)")
    parser.add_argument("--radius", type=int, default=5, help="Hop-count radius for the ptm_graph_count_radius feature (default: 5)")
    parser.add_argument("--proteins", nargs="*", default=None, help="Restrict to these Protein_IDs (default: all in the dataset)")
    parser.add_argument("--protein-workers", type=int, default=4, help="Number of PROTEINS to process concurrently (default: 4). This step is structure-fetch + graph BFS, no FoldX subprocess, so it's much cheaper than the FoldX scan and can afford higher concurrency.")
    parser.add_argument("--keep-pdbs", action="store_true", help="Keep the structure files fetched per protein instead of deleting them once features are computed")
    parser.add_argument("--keep-float64", action="store_true", help="Don't downcast the new columns to float32 when writing --merged-output")
    args = parser.parse_args()

    df = pd.read_pickle(args.dataset) if args.dataset.endswith((".pkl", ".pkl.gz", ".gz")) else pd.read_csv(args.dataset)
    protein_ids = args.proteins if args.proteins else sorted(df["Protein_ID"].unique())

    output_path = Path(args.output)
    already_done = set()
    if output_path.exists():
        try:
            already_done = set(pd.read_csv(output_path, usecols=["Protein_ID"])["Protein_ID"].unique())
            print(f"Resuming: {output_path} already has results for {len(already_done)} protein(s) -- skipping those.")
        except Exception as e:
            print(f"Could not read existing {output_path} to resume ({e}) -- starting fresh (it will be overwritten).")
            output_path.unlink(missing_ok=True)

    protein_ids = [p for p in protein_ids if p not in already_done]
    print(f"Dataset has {len(df)} mutations total across all proteins; {len(protein_ids)} protein(s) left to scan.")
    print(f"{args.protein_workers} concurrent protein(s). Radius: {args.radius} hops.")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    write_lock = threading.Lock()
    header_written = output_path.exists() and len(already_done) > 0
    n_done = 0
    n_scored_total = 0
    canonical_columns = ["Protein_ID", "Residue_Position", "ptm_graph_dist_min", "ptm_graph_count_radius", "ptm_graph_density"]

    def save_result(protein_id, result):
        nonlocal header_written, n_scored_total
        if result.empty:
            return
        with write_lock:
            result = result.reindex(columns=canonical_columns)
            result.to_csv(output_path, mode="a", header=not header_written, index=False)
            header_written = True
        n_scored_total += len(result)

    positions_by_protein = df.groupby("Protein_ID")["Residue_Position"].unique().to_dict()
    # Same structure as the rest of the 3D features (create_dataset.choose_structure)
    source_by_protein = {pid: structure_source_of(g) for pid, g in df.groupby("Protein_ID")}
    if "structure_source" not in df.columns:
        print("⚠️ Dataset has no 'structure_source' column (pickle from before the shared structure "
              "criterion) -- falling back to 'best complex whenever one exists'. Regenerate it with create_dataset.py.")

    with ThreadPoolExecutor(max_workers=args.protein_workers) as executor:
        future_to_pid = {
            executor.submit(
                process_protein_ptm, pid, positions_by_protein.get(pid, []), work_dir, args.radius,
                keep_pdbs=args.keep_pdbs, structure_source=source_by_protein.get(pid, LEGACY_SOURCE),
            ): pid
            for pid in protein_ids
        }
        for future in as_completed(future_to_pid):
            protein_id = future_to_pid[future]
            n_done += 1
            try:
                result = future.result()
                save_result(protein_id, result)
                print(f"[{n_done}/{len(protein_ids)}] {protein_id} done -- {len(result)} position(s) scored (running total: {n_scored_total})")
            except Exception as e:
                print(f"[{n_done}/{len(protein_ids)}] {protein_id} FAILED: {e}")

    if n_scored_total == 0 and not already_done:
        print("No results produced -- check logs above.")
        sys.exit(1)

    print(f"\nScan complete. Results saved incrementally to: {output_path}")

    if args.merged_output:
        final_df = pd.read_csv(output_path)
        merge_ptm_graph_features(df, final_df, args.merged_output, downcast_float32=not args.keep_float64)


if __name__ == "__main__":
    main()
