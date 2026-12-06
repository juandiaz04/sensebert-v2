#!/usr/bin/env python3
"""
window_graph_coverage.py
===========================================================================
Quick check, BEFORE training, of how much of the sequence window is already
present in the residue graph: every graph node carries its amino acid and its
exact sequence offset to the mutated residue, so a window position that appears
as a node in the mutation's neighbourhood is information the model already gets
through the graph.

For every offset -R..+R (R = constants.SEQUENCE_WINDOW_RADIUS) it reports the
fraction of mutations whose neighbourhood (protein_graph.extract_neighborhood,
exactly as the model sees it: same hops, same node cap) contains that residue,
split by graph type:
  - structure: contact-graph neighbourhood;
  - sequence_fallback: no structure for the residue (chain edges i-i+1, i-i+2);
  - no_graph: protein missing from the graph store (only the mutated residue).
Window positions beyond the sequence ends (padding 'X') are excluded.

High coverage at an offset -> the window is (almost) redundant there at the INPUT
level. Whether the trained GNN keeps that information is what
probe_graph_window.py measures.

Usage:
```
python window_graph_coverage.py --dataset dataset_final.pkl.gz --graphs protein_graphs/ --output window_coverage.csv
```
"""

import argparse

import numpy as np
import pandas as pd

from constants import AA_TO_IDX, SEQUENCE_WINDOW_RADIUS, GRAPH_MAX_HOPS, GRAPH_MAX_NODES, GRAPH_SEQ_OFFSET_CLIP
from protein_graph import load_graph_store, extract_neighborhood

KINDS = ["structure", "sequence_fallback", "no_graph"]


def main():
    parser = argparse.ArgumentParser(description="Fraction of the sequence window already present in the residue graph")
    parser.add_argument("--dataset", required=True, help="Training pickle (Protein_ID, Residue_Position, Nomenclature)")
    parser.add_argument("--graphs", required=True, help="Graph store directory (compute_protein_graph.py)")
    parser.add_argument("--output", default="window_coverage.csv", help="CSV with the coverage per offset")
    parser.add_argument("--sample", type=int, default=50000, help="Random mutations to analyse (0 = all; default: 50000)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    R = SEQUENCE_WINDOW_RADIUS
    assert GRAPH_SEQ_OFFSET_CLIP >= R, "graph_seq_offset_clip must be >= sequence_window_radius to resolve every window offset"
    offsets = list(range(-R, R + 1))

    df = pd.read_pickle(args.dataset) if args.dataset.endswith((".pkl", ".gz")) else pd.read_csv(args.dataset)
    df = df[["Protein_ID", "Residue_Position", "Nomenclature"]]
    if args.sample and len(df) > args.sample:
        df = df.sample(n=args.sample, random_state=args.seed)
    store = load_graph_store(args.graphs)

    present = {k: np.zeros(len(offsets)) for k in KINDS}
    valid = {k: np.zeros(len(offsets)) for k in KINDS}
    n_mut = dict.fromkeys(KINDS, 0)

    for pid, pos, nom in df.itertuples(index=False):
        pos = int(pos)
        graph = store.get(pid)
        nb = extract_neighborhood(graph, pos, AA_TO_IDX.get(str(nom)[0], AA_TO_IDX["X"]),
                                  max_hops=GRAPH_MAX_HOPS, max_nodes=GRAPH_MAX_NODES, offset_clip=GRAPH_SEQ_OFFSET_CLIP)
        if graph is None:
            kind, length = "no_graph", None
        else:
            kind = "structure" if nb["structural"][0] == 1 else "sequence_fallback"
            length = len(graph["seq_aa"])
        node_offsets = set((nb["seq_off"][nb["node_mask"]] - GRAPH_SEQ_OFFSET_CLIP).tolist())

        n_mut[kind] += 1
        for j, o in enumerate(offsets):
            if length is not None and not 1 <= pos + o <= length:
                continue  # padding 'X' in the window, nothing to cover
            valid[kind][j] += 1
            present[kind][j] += o in node_offsets

    rows = []
    for j, o in enumerate(offsets):
        row = {"offset": o}
        for k in KINDS:
            row[f"coverage_{k}"] = present[k][j] / valid[k][j] if valid[k][j] else np.nan
        tot_valid = sum(valid[k][j] for k in KINDS)
        row["coverage_all"] = sum(present[k][j] for k in KINDS) / tot_valid if tot_valid else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)

    print(f"\nMutations analysed: {sum(n_mut.values())} " + " | ".join(f"{k}: {n_mut[k]}" for k in KINDS))
    print("\nFraction of mutations whose graph neighbourhood contains the window residue at each offset:")
    print((out.set_index("offset") * 100).round(1).to_string(na_rep="-"))
    no_center = out[out["offset"] != 0]
    print("\nMean coverage of the window (excluding the mutated residue itself):")
    for k in KINDS + ["all"]:
        col = f"coverage_{k}"
        print(f"  {k:18s} {no_center[col].mean() * 100:5.1f} %")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
