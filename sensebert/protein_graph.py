#!/usr/bin/env python3
"""
protein_graph.py
===========================================================================
Residue graph around each mutation, WITHOUT ESM: a lightweight description of
the mutated residue's 3D neighbourhood that SenseBERT's ResidueGraphEncoder
turns into one token per neighbour.

Per protein (built once by compute_protein_graph.py, stored in a graph store):
  - seq_aa      [L]        amino acid index of every residue (constants.AA_TO_IDX)
  - annot       [L, A]     multi-hot UniProt annotations of every residue:
                           site types (constants.GRAPH_SITE_TYPES + "other site"),
                           chemical type of the modification, from its description
                           (constants.GRAPH_MODIFICATION_KEYWORDS: phosphorylation,
                           N-/O-glycosylation, sulfation, palmitoylation...)
                           and topology (constants.LOCALIZATION_FEATURE_TYPES)
  - annot_known bool       False if the UniProt annotation fetch failed
  - node_pos    [n]        UniProt position of every residue modeled in the structure
  - node_3d     [n, 5]     closeness, betweenness, salt bridge, interface (same rules
                           as the *_3d columns: residue_3d_values) + pLDDT;
                           NaN = unknown
  - edges       [m, 2]     residue contacts (side-chain center of mass distance
                           <= CONTACT_SC_COM_THRESHOLD_ANGSTROM; glycine: CA,
                           see create_dataset.residue_node_coord) plus every
                           sequence neighbour pair i, i+1 (create_dataset.is_sequence_neighbor)
  - edge_dist   [m]        side-chain center of mass distance of each contact
  - structure_source       same value as the pickle column (create_dataset.choose_structure)

Per mutation (extract_neighborhood, at training/inference time): every residue
within GRAPH_MAX_HOPS contact hops of the mutated one (closest hops first, at most
GRAPH_MAX_NODES). Without a structure for that residue, a sequence-chain fallback
(edges i-i+1, i-i+2, no distances) is used instead and flagged as such.

Only numpy + constants: importable from model.py / utils.py / predict.py without
pulling in ESM or BioPython.
"""

import pickle
from collections import deque
from pathlib import Path

import numpy as np

from sensebert.constants import (
    AA_TO_IDX, aa3_to_1, GRAPH_SITE_TYPES, LOCALIZATION_FEATURE_TYPES,
    GRAPH_MODIFICATION_FEATURE_TYPES, GRAPH_MODIFICATION_KEYWORDS,
    CONTACT_SC_COM_THRESHOLD_ANGSTROM, GRAPH_MAX_HOPS, GRAPH_MAX_NODES, GRAPH_SEQ_OFFSET_CLIP,
    SEQUENCE_WINDOW_RADIUS,
)

PAD_AA = AA_TO_IDX["X"]
NUM_SITE_COLS = len(GRAPH_SITE_TYPES) + 1                     # + "other site"
NUM_MOD_COLS = len(GRAPH_MODIFICATION_KEYWORDS)               # chemical type of the modification
NUM_TOPOLOGY_COLS = len(LOCALIZATION_FEATURE_TYPES)
NUM_ANNOT_COLS = NUM_SITE_COLS + NUM_MOD_COLS + NUM_TOPOLOGY_COLS + 1  # + "annotations known" flag
_MOD_KEYWORDS = [[k.lower() for k in kws] for kws in GRAPH_MODIFICATION_KEYWORDS.values()]
STRUCT_3D_FEATURES = ["closeness_3d", "betweenness_3d", "salt_bridge_3d", "is_interface_3d", "plddt"]
NUM_3D_COLS = len(STRUCT_3D_FEATURES)
NUM_EDGE_FEATURES = 3                                          # distance, "no distance" flag, sequence separation


def sequence_window(sequence, center_pos, radius=SEQUENCE_WINDOW_RADIUS):
    """WT residues center_pos-radius .. center_pos+radius (center_pos 1-based), padded with
    'X' beyond the sequence ends: 2*radius+1 characters, mutated residue exactly in the
    middle. Single definition for create_dataset.py (Sequence_Window column), predict.py
    and predict_full_protein.py."""
    return "".join(
        sequence[p - 1] if 1 <= p <= len(sequence) else "X"
        for p in range(center_pos - radius, center_pos + radius + 1)
    )


def residue_3d_values(struct_map, uses_interface, pos, wt_aa):
    """The 4 per-residue 3D features with the training rules: the residue must exist in
    the structure AND match the expected WT amino acid, otherwise all four are NaN
    (= unknown; imputed + flagged inside SenseBERT, masked out of reconstruction).
    For a complex, salt_bridge_3d holds the interface flag (as it always has in this
    pipeline); for the AlphaFold monomer, is_interface_3d is 0 (no partner chain).
    Single source of truth for the *_3d pickle columns AND the residue graph nodes."""
    info = struct_map.get(pos) if struct_map else None
    if not info or (aa3_to_1(info.get("resname_3d", "")) or "X") != wt_aa:
        return {"closeness_3d": np.nan, "betweenness_3d": np.nan, "salt_bridge_3d": np.nan, "is_interface_3d": np.nan}
    return {
        "closeness_3d": info["closeness_3d"],
        "betweenness_3d": info["betweenness_3d"],
        "salt_bridge_3d": info["is_interface"] if uses_interface else info["salt_bridge_3d"],
        "is_interface_3d": info["is_interface"] if uses_interface else 0,
    }


# ---------------------------------------------------------------------------
# Building (once per protein)
# ---------------------------------------------------------------------------
def _modification_columns(row):
    """Indices (within the NUM_MOD_COLS block) of the chemical modification types whose
    keywords appear in the row's UniProt description; empty for non-modification features."""
    if row["Feature"] not in GRAPH_MODIFICATION_FEATURE_TYPES:
        return []
    desc = str(row.get("Description") or "").lower()
    return [j for j, kws in enumerate(_MOD_KEYWORDS) if any(k in desc for k in kws)]


def _annotation_matrix(length, uniprot_rows):
    """[L, NUM_SITE_COLS + NUM_MOD_COLS + NUM_TOPOLOGY_COLS] multi-hot from
    create_dataset.download_uniprot_features rows: site/feature type, chemical type of
    the modification (from the description) and topology."""
    annot = np.zeros((length, NUM_SITE_COLS + NUM_MOD_COLS + NUM_TOPOLOGY_COLS), dtype=np.uint8)
    for row in uniprot_rows or []:
        try:
            start, end = int(row["Start"]), int(row["End"])
        except (TypeError, ValueError):
            continue  # position not known in UniProt ("?")
        if row["General_type"] == "PTM":
            # Site-level features. Two-residue ones (disulfide bonds) are stored as
            # (cys1, cys2): mark both residues, not the span between them.
            col = GRAPH_SITE_TYPES.index(row["Feature"]) if row["Feature"] in GRAPH_SITE_TYPES else NUM_SITE_COLS - 1
            mod_cols = [NUM_SITE_COLS + j for j in _modification_columns(row)]
            for p in {start, end}:
                if 1 <= p <= length:
                    annot[p - 1, col] = 1
                    annot[p - 1, mod_cols] = 1
        elif row["General_type"] == "Localization" and row["Feature"] in LOCALIZATION_FEATURE_TYPES:
            col = NUM_SITE_COLS + NUM_MOD_COLS + LOCALIZATION_FEATURE_TYPES.index(row["Feature"])
            annot[max(start, 1) - 1:min(end, length), col] = 1
    return annot


def build_protein_graph(sequence, uniprot_rows, struct_map, uses_interface, structure_source):
    """Builds the stored graph of one protein (see module docstring).
    Args:
    sequence (str): Canonical UniProt sequence.
    uniprot_rows (list | None): create_dataset.download_uniprot_features output; None if
    that fetch failed (annotations unknown, flagged per node).
    struct_map (dict | None): create_dataset.load_structure / choose_structure output for
    the protein's structure_source (each residue must carry 'sc_com' and 'plddt'); None if
    there is no structure (only the sequence-chain fallback will be available).
    uses_interface (bool): True for a complex (see residue_3d_values).
    structure_source (str | None): The pickle's structure_source value.
    Returns:
    dict with the arrays described in the module docstring.
    """
    length = len(sequence)
    node_pos, node_3d, coords = [], [], []
    for pos in sorted(struct_map or {}):
        info = struct_map[pos]
        if not (1 <= pos <= length) or info.get("sc_com") is None:
            continue
        vals = residue_3d_values(struct_map, uses_interface, pos, sequence[pos - 1])
        node_pos.append(pos)
        node_3d.append([vals[c] for c in STRUCT_3D_FEATURES[:4]] + [info.get("plddt", np.nan)])
        coords.append(info["sc_com"])

    edges = np.zeros((0, 2), dtype=np.int32)
    edge_dist = np.zeros(0, dtype=np.float32)
    if len(coords) >= 2:
        xyz = np.asarray(coords, dtype=np.float32)
        dmat = np.sqrt(((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1))
        pos = np.asarray(node_pos)
        seq_neighbor = np.abs(pos[:, None] - pos[None, :]) == 1  # struct_map holds one chain
        iu, ju = np.nonzero(np.triu((dmat <= CONTACT_SC_COM_THRESHOLD_ANGSTROM) | seq_neighbor, k=1))
        edges = np.stack([iu, ju], axis=1).astype(np.int32)
        edge_dist = dmat[iu, ju].astype(np.float32)

    return {
        "seq_aa": np.array([AA_TO_IDX.get(a, PAD_AA) for a in sequence], dtype=np.uint8),
        "annot": _annotation_matrix(length, uniprot_rows),
        "annot_known": uniprot_rows is not None,
        "node_pos": np.asarray(node_pos, dtype=np.int32),
        "node_3d": np.asarray(node_3d, dtype=np.float32).reshape(-1, NUM_3D_COLS),
        "edges": edges,
        "edge_dist": edge_dist,
        "structure_source": structure_source,
    }


# ---------------------------------------------------------------------------
# Graph store (one pickle per protein in a directory)
# ---------------------------------------------------------------------------
def save_protein_graph(store_dir, protein_id, graph):
    store_dir = Path(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    tmp = store_dir / f"{protein_id}.pkl.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(store_dir / f"{protein_id}.pkl")  # atomic: an interrupted run never leaves a half-written graph


def load_graph_store(store_dir):
    """{protein_id: graph} for every graph in the store directory."""
    store = {}
    for path in sorted(Path(store_dir).glob("*.pkl")):
        with open(path, "rb") as f:
            store[path.name[:-len(".pkl")]] = pickle.load(f)
    print(f"Loaded {len(store)} protein graphs from {store_dir}")
    return store


def compute_graph_3d_stats(graph_store, protein_ids, eps=1e-6):
    """Mean/std of the node 3D features over the given (TRAIN) proteins, ignoring NaN,
    for SenseBERT's ResidueGraphEncoder input standardization."""
    blocks = [graph_store[p]["node_3d"] for p in protein_ids if p in graph_store and len(graph_store[p]["node_3d"])]
    if not blocks:
        return np.zeros(NUM_3D_COLS, dtype=np.float32), np.ones(NUM_3D_COLS, dtype=np.float32)
    allv = np.concatenate(blocks, axis=0)
    with np.errstate(all="ignore"):
        mean = np.nanmean(allv, axis=0)
        std = np.nanstd(allv, axis=0)
    mean = np.nan_to_num(mean, nan=0.0).astype(np.float32)
    std = np.nan_to_num(std, nan=1.0)
    # A feature constant in train (e.g. interface when every train protein is AlphaFold)
    # is left unscaled: dividing by ~0 would blow up any different value at inference
    std = np.where(std < eps, 1.0, std).astype(np.float32)
    return mean, std


# ---------------------------------------------------------------------------
# Neighbourhood of one mutation (at training / inference time)
# ---------------------------------------------------------------------------
def _prepare(graph):
    """Lazily adds the lookup structures (position -> node, CSR adjacency) to a stored graph."""
    if "_pos2node" not in graph:
        n = len(graph["node_pos"])
        graph["_pos2node"] = {int(p): i for i, p in enumerate(graph["node_pos"])}
        src = np.concatenate([graph["edges"][:, 0], graph["edges"][:, 1]])
        dst = np.concatenate([graph["edges"][:, 1], graph["edges"][:, 0]])
        dist = np.concatenate([graph["edge_dist"], graph["edge_dist"]])
        order = np.argsort(src, kind="stable")
        graph["_indptr"] = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=n))]).astype(np.int64)
        graph["_indices"] = dst[order].astype(np.int64)
        graph["_dists"] = dist[order]
    return graph


def extract_neighborhood(graph, center_pos, wt_idx, max_hops=GRAPH_MAX_HOPS, max_nodes=GRAPH_MAX_NODES,
                         offset_clip=GRAPH_SEQ_OFFSET_CLIP):
    """Padded arrays describing the neighbourhood of the residue at `center_pos`.
    Node 0 is always the mutated residue.
    Three cases:
      - the residue is modeled in the protein's structure: contact-graph BFS
        (structural = 1, edges carry side-chain center of mass distances);
      - the protein is in the store but the residue has no structure: sequence-chain
        fallback, edges i-i+1 / i-i+2 without distance (structural = 0);
      - the protein is not in the store at all: the mutated residue alone, with its
        WT amino acid and every annotation unknown (structural = 0).
    Returns a dict of numpy arrays (collated into batched tensors by the DataLoader):
      aa [N], annot [N, NUM_ANNOT_COLS], x3d [N, NUM_3D_COLS] (NaN = unknown),
      hop [N], seq_off [N] (offset + offset_clip, clipped), node_mask [N],
      adj [N, N] (self loops included, also on padding), edge_dist [N, N] (NaN = none),
      structural [1].
    """
    N = max_nodes
    out = {
        "aa": np.full(N, PAD_AA, dtype=np.int64),
        "annot": np.zeros((N, NUM_ANNOT_COLS), dtype=np.float32),
        "x3d": np.full((N, NUM_3D_COLS), np.nan, dtype=np.float32),
        "hop": np.zeros(N, dtype=np.int64),
        "seq_off": np.full(N, offset_clip, dtype=np.int64),
        "node_mask": np.zeros(N, dtype=bool),
        "adj": np.eye(N, dtype=bool),
        "edge_dist": np.full((N, N), np.nan, dtype=np.float32),
        "structural": np.zeros(1, dtype=np.float32),
    }
    np.fill_diagonal(out["edge_dist"], 0.0)

    if graph is None:
        out["aa"][0] = wt_idx
        out["node_mask"][0] = True
        return out

    graph = _prepare(graph)
    length = len(graph["seq_aa"])
    center_node = graph["_pos2node"].get(int(center_pos))

    if center_node is not None:
        # Contact-graph BFS; closest hops first, then closest in sequence
        hop_of = {center_node: 0}
        queue = deque([center_node])
        while queue:
            u = queue.popleft()
            if hop_of[u] == max_hops:
                continue
            for v in graph["_indices"][graph["_indptr"][u]:graph["_indptr"][u + 1]]:
                v = int(v)
                if v not in hop_of:
                    hop_of[v] = hop_of[u] + 1
                    queue.append(v)
        nodes = sorted(hop_of, key=lambda n: (hop_of[n], abs(int(graph["node_pos"][n]) - center_pos)))[:N]
        positions = [int(graph["node_pos"][n]) for n in nodes]
        hops = [hop_of[n] for n in nodes]
        local = {n: k for k, n in enumerate(nodes)}
        for k, n in enumerate(nodes):
            out["x3d"][k] = graph["node_3d"][n]
            for j in range(graph["_indptr"][n], graph["_indptr"][n + 1]):
                kk = local.get(int(graph["_indices"][j]))
                if kk is not None:
                    out["adj"][k, kk] = True
                    out["edge_dist"][k, kk] = graph["_dists"][j]
        out["structural"][0] = 1.0
    else:
        # Sequence-chain fallback (edges i-i+1, i-i+2): hop = ceil(|offset| / 2)
        reach = 2 * max_hops
        offsets = sorted((o for o in range(-reach, reach + 1) if 1 <= center_pos + o <= length), key=abs)[:N]
        positions = [center_pos + o for o in offsets]
        hops = [(abs(o) + 1) // 2 for o in offsets]
        for k, p in enumerate(positions):
            for kk, q in enumerate(positions):
                if 1 <= abs(p - q) <= 2:
                    out["adj"][k, kk] = True  # edge without distance (stays NaN)
        if not positions:  # position outside the stored sequence: mutated residue alone
            positions, hops = [center_pos], [0]

    for k, (p, h) in enumerate(zip(positions, hops)):
        in_seq = 1 <= p <= length
        out["aa"][k] = graph["seq_aa"][p - 1] if in_seq else (wt_idx if p == center_pos else PAD_AA)
        if in_seq:
            out["annot"][k, :-1] = graph["annot"][p - 1]
        out["annot"][k, -1] = float(graph["annot_known"])
        out["hop"][k] = min(h, max_hops)
        out["seq_off"][k] = int(np.clip(p - center_pos, -offset_clip, offset_clip)) + offset_clip
        out["node_mask"][k] = True
    return out
