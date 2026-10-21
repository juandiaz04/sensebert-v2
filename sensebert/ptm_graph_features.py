#!/usr/bin/env python3
"""
ptm_graph_features.py
===========================================================================
Graph-based PTM (post-translational modification) proximity features.

Distance_to_Nearest_PTM (create_dataset.py) is a linear/sequence-position
distance to the single nearest PTM -- it says nothing about 3D structure, and
it only looks at the nearest PTM, ignoring everything else on the protein.

This module computes, for every residue of a protein, how close it is (in
CONTACT-GRAPH HOPS, not sequence position or physical distance) to ALL of the
protein's PTM sites at once:
  - ptm_graph_dist_min:    hop-distance to the nearest PTM
  - ptm_graph_count_radius: number of PTMs within `radius` hops
  - ptm_graph_density:     sum(1 / (1 + hop_distance)) over every PTM site

Structure sourcing and residue-numbering translation reuse the same,
already-validated helpers foldx_features.py uses (get_reference_structure,
fetch_unp_to_pdb_map), so coverage and numbering
match whatever the FoldX scan and closeness_3d/betweenness_3d already achieve.
The contact graph itself uses the same contact rule as create_dataset.py's
extract_3d_structural_features (side-chain centers of mass within 5A,
create_dataset.residue_node_coord, plus sequence neighbours i, i+1), for
geometric consistency with those existing columns -- but only needs
connectivity (unweighted hop count via BFS), not edge weights.

NOT part of the model training/inference pipeline by itself -- see
compute_feature_graph.py for the batch driver that scans a full training
pickle and merges the results in, mirroring foldx_features.py's own workflow.
"""

from pathlib import Path

import networkx as nx
import numpy as np
from Bio.PDB import PDBParser

from sensebert.create_dataset import download_uniprot_features, residue_node_coord, is_sequence_neighbor
from sensebert.foldx_features import (
    get_reference_structure,
    fetch_unp_to_pdb_map,
    LEGACY_SOURCE,
)
from sensebert.constants import CONTACT_SC_COM_THRESHOLD_ANGSTROM, DISULFIDE_BOND_TYPE

CONTACT_THRESHOLD = CONTACT_SC_COM_THRESHOLD_ANGSTROM  # matches create_dataset.py's extract_3d_structural_features -- MUST stay in sync for geometric consistency with closeness_3d/betweenness_3d


def fetch_protein_ptm_sites(protein_id: str):
    """Full list of (start, end) UniProt-numbered spans for every PTM site on the
    protein -- same source and filter as create_dataset.py's nearest-PTM loop
    (General_type == "PTM", excluding "Disulfide bond"), but keeping ALL of them
    instead of reducing to the nearest one.

    Returns None if the UniProt fetch itself failed (download_uniprot_features
    returned None -- network error or non-200), distinct from an empty list,
    which means the fetch succeeded and the protein genuinely has zero PTM
    annotations. Conflating these two was masking whether "zero usable PTM
    sites" in the batch scan meant real biology (common for unreviewed TrEMBL
    accessions, which get far less manual PTM curation than Swiss-Prot) or a
    silent fetch failure.
    """
    rows = download_uniprot_features(protein_id)
    if rows is None:
        return None
    return [
        (int(r["Start"]), int(r["End"]))
        for r in rows
        if r["General_type"] == "PTM" and r["Feature"] != DISULFIDE_BOND_TYPE
    ]


def build_residue_contact_graph(pdb_path: Path, chain_id: str, distance_threshold: float = CONTACT_THRESHOLD):
    """Unweighted residue-contact graph for one chain: nodes are PDB author
    residue positions (int), edges connect residues whose side-chain centers of
    mass (create_dataset.residue_node_coord; CA for glycine) are within
    `distance_threshold` Angstroms, plus every sequence neighbour pair i, i+1. Only connectivity is needed here (hop count
    via BFS), unlike create_dataset.py's weighted version used for centrality.
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", str(pdb_path))

    positions, coords, residues = [], [], []
    for chain in structure[0]:
        if chain.id != chain_id:
            continue
        for res in chain:
            if res.id[0] != " ":
                continue
            node_coord = residue_node_coord(res)
            if node_coord is not None:
                positions.append(res.id[1])
                coords.append(node_coord)
                residues.append(res)
        break

    G = nx.Graph()
    G.add_nodes_from(positions)
    coords = np.array(coords) if coords else np.zeros((0, 3))
    n = len(positions)
    for i in range(n):
        for j in range(i + 1, n):
            if (np.linalg.norm(coords[i] - coords[j]) <= distance_threshold
                    or is_sequence_neighbor(residues[i], residues[j])):
                G.add_edge(positions[i], positions[j])
    return G


def compute_ptm_graph_features_for_protein(G: nx.Graph, ptm_positions, radius: int = 5):
    """BFS (unweighted hop count) from every PTM-bearing residue, aggregating per
    residue: minimum hop-distance to any PTM, count of PTMs within `radius` hops,
    and a smooth density score sum(1/(1+hop_distance)) over all PTMs. One BFS per
    PTM site (cheap: O(num_ptms * (V+E))), computed for every residue in the graph
    at once -- not per mutation.
    A residue with NO PTM reachable (the protein has no PTM sites, or none in its
    connected component) gets (inf, 0, 0): a real, known "no PTM" result -- distinct
    from NaN, which the callers reserve for "unknown" (no valid structure).
    Returns {residue_position: (min_dist, count_in_radius, density)} for every node.
    """
    ptm_positions = sorted(set(p for p in ptm_positions if p in G))
    per_ptm_dists = [nx.single_source_shortest_path_length(G, ptm_pos) for ptm_pos in ptm_positions]

    features = {}
    for node in G.nodes:
        dists = [d[node] for d in per_ptm_dists if node in d]
        if not dists:
            features[node] = (float("inf"), 0, 0.0)
            continue
        min_dist = min(dists)
        count_in_radius = sum(1 for d in dists if d <= radius)
        density = sum(1.0 / (1.0 + d) for d in dists)
        features[node] = (float(min_dist), int(count_in_radius), float(density))
    return features


def get_protein_ptm_graph_features(protein_id: str, work_dir: Path, radius: int = 5, structure_source=LEGACY_SOURCE):
    """Top-level orchestration: fetch/reuse the protein's 3D structure (the one decided
    by create_dataset.choose_structure, passed as `structure_source` -- see
    foldx_features.get_reference_structure), translate
    UniProt PTM positions into this structure's numbering, build the contact
    graph, and compute graph-based PTM proximity features for every residue.

    Returns {uniprot_residue_position: (min_dist, count_in_radius, density)},
    always keyed by UniProt (canonical) numbering regardless of which tier
    (real PDB complex vs AlphaFold monomer) or internal numbering was used --
    callers never need to know about PDB author-numbering translation.

    Returns None ("unknown", callers store NaN) if no structure could be fetched,
    the SIFTS mapping failed (complex tier), the UniProt PTM fetch itself failed, or
    UniProt reports PTMs but none of them could be placed on the structure
    (numbering offset, or all of them outside the modeled region).
    When the protein genuinely has zero PTM sites, every structure residue is
    returned with (inf, 0, 0) -- a real "no PTM" result, not a failure.
    """
    pdb_path, receptor_chain, partner_chain, is_complex, pdb_id, residue_lookup = get_reference_structure(
        protein_id, work_dir, strip_to_receptor_only=True, structure_source=structure_source
    )
    if pdb_path is None:
        return None

    pos_map, inv_pos_map = {}, {}
    if is_complex:
        pos_map = fetch_unp_to_pdb_map(pdb_id, protein_id, receptor_chain)
        if not pos_map:
            print(f"  [{protein_id}] no SIFTS UniProt<->PDB mapping for {pdb_id} chain {receptor_chain} -- treating as unknown")
            return None
        inv_pos_map = {pdb_pos: unp_pos for unp_pos, pdb_pos in pos_map.items()}

    ptm_spans = fetch_protein_ptm_sites(protein_id)
    if ptm_spans is None:
        print(f"  [{protein_id}] UniProt PTM annotation fetch failed -- treating as unknown, not zero")
        return None

    ptm_struct_positions = []
    for start, end in ptm_spans:
        for unp_pos in range(start, end + 1):
            # Complex tier: only SIFTS-mapped positions. Falling back to the UniProt
            # number would place the PTM on an unrelated residue in author numbering.
            struct_pos = pos_map.get(unp_pos) if is_complex else unp_pos
            if struct_pos is not None and struct_pos in residue_lookup:
                ptm_struct_positions.append(struct_pos)

    # UniProt reported PTMs but NONE of them landed on a residue the structure
    # actually models -- almost always a UniProt<->structure numbering offset
    # (stale/version-mismatched entries, common for unreviewed TrEMBL
    # accessions -- the exact same failure mode foldx_features.py's
    # verify_residue_identity was built to catch for mutation positions) rather
    # than the protein truly having zero PTMs. It is "unknown" (None), not the
    # "no PTM" result a genuinely PTM-free protein produces.
    if ptm_spans and not ptm_struct_positions:
        print(f"  [{protein_id}] UniProt reported {len(ptm_spans)} PTM site(s) but NONE mapped onto the "
              f"{len(residue_lookup)}-residue structure -- likely a UniProt<->structure numbering offset "
              f"(or all PTMs outside the modeled region) -- treating as unknown, not zero PTMs")
        return None
    if not ptm_spans:
        print(f"  [{protein_id}] no PTM sites annotated in UniProt -- every residue gets the 'no PTM' value (inf, 0, 0)")

    G = build_residue_contact_graph(pdb_path, receptor_chain)
    raw_features = compute_ptm_graph_features_for_protein(G, ptm_struct_positions, radius=radius)

    if is_complex:
        return {
            inv_pos_map[struct_pos]: vals
            for struct_pos, vals in raw_features.items()
            if struct_pos in inv_pos_map
        }
    return raw_features
