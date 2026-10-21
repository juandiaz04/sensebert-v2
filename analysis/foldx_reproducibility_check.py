#!/usr/bin/env python3
"""
foldx_reproducibility_check.py
===========================================================================
Control experiment backing the Methods justification for using
numberOfRuns=1 in the full training-corpus FoldX scan (foldx_features.py).

For a random sample of N mutations, repairs each protein's reference
structure ONCE and then runs FoldX BuildModel TWICE on that same repaired
structure -- once at numberOfRuns=1 and once at numberOfRuns=5 -- so the two
estimates are directly comparable and repair cost isn't paid twice.

Reports and plots the distribution of (1-run - 5-run-average) energy across
the sample:
  - its MEAN quantifies systematic bias (should be close to 0: no bias,
    just sampling variance)
  - its STANDARD DEVIATION quantifies the noise introduced by using a
    single replica -- the number to compare against FoldX's own reported
    precision vs experimental ddG (Guerois et al., 2002: ~0.75-0.84 kcal/mol)

Usage:
```
python foldx_reproducibility_check.py --dataset dataset.pkl --n-mutations 100 \
    --foldx-bin /path/to/foldx --output-fig supplementary_foldx_reproducibility.png \
    --output-csv foldx_reproducibility_raw.csv --seed 42
```
"""

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sensebert.foldx_features import (
    get_reference_structure, repair_structure, run_build_model, write_mutant_list,
    parse_nomenclature, verify_residue_identity, fetch_unp_to_pdb_map,
)


def run_both_num_runs(protein_id: str, mutations_df: pd.DataFrame, foldx_bin: str, base_work_dir: Path):
    """Repairs the reference structure once, then runs BuildModel at numberOfRuns=1
    and numberOfRuns=5 on that SAME repaired structure for the SAME mutation list.
    Returns (df_1run, df_5run) each with Protein_ID/Nomenclature attached, or None
    if the protein has no usable structure or every mutation gets filtered out.
    """
    protein_work_dir = base_work_dir / protein_id
    shutil.rmtree(protein_work_dir, ignore_errors=True)
    protein_work_dir.mkdir(parents=True, exist_ok=True)

    pdb_path, receptor_chain, partner_chain, is_complex, pdb_id, residue_lookup = get_reference_structure(
        protein_id, protein_work_dir, strip_to_receptor_only=True
    )
    if pdb_path is None:
        print(f"  [{protein_id}] no structure available -- skipping")
        return None

    pos_map = {}
    if is_complex:
        pos_map = fetch_unp_to_pdb_map(pdb_id, protein_id, receptor_chain)
        if not pos_map:
            print(f"  [{protein_id}] no SIFTS mapping -- skipping")
            return None

    mutations, valid_rows = [], []
    for _, row in mutations_df.iterrows():
        try:
            wt_aa, pos, mut_aa = parse_nomenclature(row["Nomenclature"])
        except ValueError:
            continue
        if is_complex:
            mapped_pos = pos_map.get(pos)
            if mapped_pos is None:
                continue
            pos = mapped_pos
        if not verify_residue_identity(residue_lookup, pos, wt_aa):
            continue
        mutations.append((wt_aa, pos, mut_aa))
        valid_rows.append(row["Nomenclature"])

    if not mutations:
        print(f"  [{protein_id}] no mutation survived structure verification -- skipping")
        return None

    try:
        repaired_pdb = repair_structure(foldx_bin, pdb_path, protein_work_dir)
    except Exception as e:
        print(f"  [{protein_id}] RepairPDB failed: {e}")
        return None

    # FoldX's Dif_*.fxout writes ONE ROW PER RUN when numberOfRuns > 1, not a single
    # pre-averaged row per mutation (confirmed empirically: numberOfRuns=5 on a single
    # mutation produced 5 rows). With several mutations in one call, the row order
    # mixing mutations and runs together is not something we can safely assume without
    # direct evidence -- so here each mutation gets its OWN FoldX call, one at a time:
    # whatever rows come back unambiguously all belong to that one mutation, and we
    # average them ourselves rather than trusting FoldX's internal averaging (or
    # guessing its row-grouping order).
    run1_rows, run5_rows = [], []
    for i, (mutation, nomenclature) in enumerate(zip(mutations, valid_rows)):
        row_by_tag = {}
        for tag, n_runs in [("run1", 1), ("run5", 5)]:
            sub_dir = protein_work_dir / f"mut{i}_{tag}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            local_pdb = sub_dir / repaired_pdb.name
            shutil.copy(repaired_pdb, local_pdb)
            mutant_list_path = sub_dir / "individual_list_input.txt"
            write_mutant_list([mutation], receptor_chain, mutant_list_path)
            try:
                df = run_build_model(foldx_bin, local_pdb, mutant_list_path, sub_dir, n_runs)
            except Exception as e:
                print(f"  [{protein_id}] BuildModel ({tag}, {nomenclature}) failed: {e}")
                row_by_tag = None
                break
            if len(df) != n_runs:
                print(f"  [{protein_id}] WARNING: {tag} for {nomenclature} produced {len(df)} rows, expected {n_runs} -- skipping this mutation")
                row_by_tag = None
                break
            numeric_cols = df.select_dtypes(include="number").columns
            avg = df[numeric_cols].mean().to_dict()
            avg["Nomenclature"] = nomenclature
            avg["Protein_ID"] = protein_id
            avg["n_runs_averaged"] = len(df)
            row_by_tag[tag] = avg
        if row_by_tag is not None:
            run1_rows.append(row_by_tag["run1"])
            run5_rows.append(row_by_tag["run5"])

    shutil.rmtree(protein_work_dir, ignore_errors=True)
    if not run1_rows:
        return None
    return pd.DataFrame(run1_rows), pd.DataFrame(run5_rows)


def main():
    parser = argparse.ArgumentParser(description="1-run vs 5-run FoldX reproducibility control experiment")
    parser.add_argument("--dataset", required=True, help="Training PKL with columns Protein_ID, Nomenclature")
    parser.add_argument("--n-mutations", type=int, default=100, help="Random sample size (default: 100)")
    parser.add_argument("--foldx-bin", required=True, help="Path to the FoldX5 executable")
    parser.add_argument("--work-dir", default="foldx_repro_work", help="Scratch directory")
    parser.add_argument("--output-fig", default="supplementary_foldx_reproducibility.png")
    parser.add_argument("--output-csv", default="foldx_reproducibility_raw.csv")
    parser.add_argument("--energy-term", default="total energy", help="Column from FoldX's Dif_*.fxout to compare (default: 'total energy')")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_pickle(args.dataset) if args.dataset.endswith(".pkl") else pd.read_csv(args.dataset)
    sample = df.sample(n=args.n_mutations, random_state=args.seed).reset_index(drop=True)
    print(f"Sampled {len(sample)} mutations across {sample['Protein_ID'].nunique()} protein(s), seed={args.seed}")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    all_1run, all_5run = [], []
    for protein_id, group in sample.groupby("Protein_ID"):
        print(f"\n{protein_id} ({len(group)} mutation(s) in the sample)")
        result = run_both_num_runs(protein_id, group, args.foldx_bin, work_dir)
        if result is None:
            continue
        df1, df5 = result
        all_1run.append(df1)
        all_5run.append(df5)

    if not all_1run:
        print("\nNo successful comparisons -- nothing to plot.")
        return

    df_1run = pd.concat(all_1run, ignore_index=True)
    df_5run = pd.concat(all_5run, ignore_index=True)
    merged = df_1run.merge(df_5run, on=["Protein_ID", "Nomenclature"], suffixes=("_1run", "_5run"))

    col_1, col_5 = f"{args.energy_term}_1run", f"{args.energy_term}_5run"
    if col_1 not in merged.columns or col_5 not in merged.columns:
        print(f"\nColumn '{args.energy_term}' not found. Available columns: {sorted(set(c.rsplit('_', 1)[0] for c in merged.columns if c.endswith(('_1run', '_5run'))))}")
        return

    merged["diff"] = merged[col_1] - merged[col_5]
    merged.to_csv(args.output_csv, index=False)

    n = len(merged)
    mean_diff = merged["diff"].mean()
    std_diff = merged["diff"].std()
    print(f"\n{'=' * 60}\nN = {n} mutations successfully compared")
    print(f"Mean(1run - 5run_avg) = {mean_diff:.4f} kcal/mol  (bias check -- should be close to 0)")
    print(f"Std(1run - 5run_avg)  = {std_diff:.4f} kcal/mol  (single-replica sampling noise)")
    print("Reference: Guerois et al. 2002 report ~0.75-0.84 kcal/mol std vs experimental ddG")

    plt.figure(figsize=(7, 5))
    plt.hist(merged["diff"], bins=20, color="#4C72B0", edgecolor="white", alpha=0.85)
    plt.axvline(0, color="black", linestyle="--", linewidth=1, label="No bias (0)")
    plt.axvline(mean_diff, color="darkorange", linestyle="-", linewidth=1.5, label=f"Mean = {mean_diff:.3f}")
    plt.xlabel(f"$\\Delta\\Delta G$ (1 run) $-$ $\\Delta\\Delta G$ (5-run average) [kcal/mol] -- {args.energy_term}")
    plt.ylabel("Number of mutations")
    plt.title(f"FoldX single-replica sampling noise (N={n})\nstd = {std_diff:.3f} kcal/mol")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_fig, dpi=300)

    print(f"\nSaved figure: {args.output_fig}")
    print(f"Saved raw data: {args.output_csv}")


if __name__ == "__main__":
    main()
