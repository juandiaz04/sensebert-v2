#!/usr/bin/env python3
"""
compute_protein_graph.py
===========================================================================
Builds the residue graph (protein_graph.py) of every protein in a training
pickle and writes it to a graph store directory (one <Protein_ID>.pkl each),
which train.py / cross_validate.py / valid_binary.py take via --graphs.

Uses the structure already decided for each protein by create_dataset.py
(the 'structure_source' column), so the graph is built on exactly the same
structure as the *_3d columns, FoldX and the PTM-graph features.

Resumable: proteins already present in the store are skipped. Proteins whose
sequence cannot be fetched get no graph; the model then sees only the mutated
residue for them (protein_graph.extract_neighborhood).

Usage:
```
python compute_protein_graph.py --dataset dataset_final.pkl --output graph_store/ --protein-workers 8
```
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from sensebert.create_dataset import download_uniprot_features, fetch_full_sequence, load_structure
from sensebert.foldx_features import LEGACY_SOURCE, structure_source_of
from sensebert.protein_graph import build_protein_graph, save_protein_graph


def process_protein_graph(protein_id, structure_source, store_dir):
    sequence = fetch_full_sequence(protein_id)
    if not sequence:
        return protein_id, "no sequence (skipped)"
    uniprot_rows = download_uniprot_features(protein_id)  # None = fetch failed -> annotations flagged unknown
    struct_map, uses_interface = load_structure(protein_id, structure_source)
    graph = build_protein_graph(sequence, uniprot_rows, struct_map, uses_interface, structure_source)
    save_protein_graph(store_dir, protein_id, graph)
    return protein_id, (f"{len(graph['node_pos'])} structure nodes, {len(graph['edges'])} contacts"
                        + ("" if uniprot_rows is not None else ", annotations unknown"))


def main():
    parser = argparse.ArgumentParser(description="Build the residue graph of every protein in a training pickle")
    parser.add_argument("--dataset", required=True, help="Training PKL with Protein_ID and structure_source (create_dataset.py)")
    parser.add_argument("--output", required=True, help="Graph store directory (one <Protein_ID>.pkl per protein); proteins already in it are skipped")
    parser.add_argument("--proteins", nargs="*", default=None, help="Restrict to these Protein_IDs (default: all in the dataset)")
    parser.add_argument("--protein-workers", type=int, default=4, help="Proteins processed concurrently (network-bound; default: 4)")
    args = parser.parse_args()

    df = pd.read_pickle(args.dataset) if args.dataset.endswith((".pkl", ".pkl.gz", ".gz")) else pd.read_csv(args.dataset)
    if "structure_source" not in df.columns:
        print("❌ The dataset has no 'structure_source' column: regenerate it with create_dataset.py first, "
              "so the graphs use the same structures as the rest of the 3D features.")
        sys.exit(1)

    store_dir = Path(args.output)
    store_dir.mkdir(parents=True, exist_ok=True)
    done = {p.name[:-len(".pkl")] for p in store_dir.glob("*.pkl")}

    sources = {pid: structure_source_of(g) for pid, g in df.groupby("Protein_ID")}
    protein_ids = args.proteins if args.proteins else sorted(sources)
    protein_ids = [p for p in protein_ids if p not in done]
    print(f"{len(done)} graph(s) already in {store_dir}; {len(protein_ids)} protein(s) left to build "
          f"with {args.protein_workers} worker(s).")

    with ThreadPoolExecutor(max_workers=args.protein_workers) as executor:
        futures = {
            executor.submit(process_protein_graph, pid, sources.get(pid, LEGACY_SOURCE), store_dir): pid
            for pid in protein_ids
        }
        for i, future in enumerate(as_completed(futures), 1):
            pid = futures[future]
            try:
                _, msg = future.result()
                print(f"[{i}/{len(protein_ids)}] {pid}: {msg}")
            except Exception as e:
                print(f"[{i}/{len(protein_ids)}] {pid} FAILED: {e}")

    print(f"\nDone. Graph store: {store_dir}")


if __name__ == "__main__":
    main()
