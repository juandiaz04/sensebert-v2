#!/usr/bin/env python3
"""
constants.py
===========================================================================
Single canonical source for hardcoded reference/lookup data (amino acid
indices and codes, physical-property/BLOSUM62 tables, vocabularies, and
structural distance thresholds) that used to be independently copy-pasted
across several scripts -- with no error if a copy silently drifted from the
others (it already had: the 3-letter amino acid code was 'ALA' in
foldx_features.py but 'Ala' in valid_cluster.py).

The raw values live in constants.json (inspectable/diffable outside Python,
no risk of accidental in-process mutation); this module loads it once and
exposes ready-to-use Python objects. Every other script should import from
HERE, never read constants.json directly.
"""

import json
from pathlib import Path

_DATA = json.loads((Path(__file__).parent / "constants.json").read_text())

# --- The 20 real amino acids, canonical order (no 'X') ---
AMINO_ACIDS = _DATA["amino_acids"]

# --- Amino acid index (1-letter -> 0-20, 20 = 'X' unknown/padding) ---
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS + ["X"])}
IDX_TO_AA = {i: aa for aa, i in AA_TO_IDX.items()}

# --- Amino acid 3-letter code, canonically UPPERCASE ('ALA'), matching FoldX/PDB ---
AA1_TO_AA3 = _DATA["aa1_to_aa3"]
AA3_TO_AA1 = {v: k for k, v in AA1_TO_AA3.items()}


def aa1_to_3(code: str):
    """1-letter -> 3-letter uppercase code (e.g. 'a' or 'A' -> 'ALA'). Normalizes
    case internally so callers can't forget to -- that's exactly the bug class
    that let foldx_features.py and valid_cluster.py silently diverge before."""
    return AA1_TO_AA3.get(code.upper())


def aa3_to_1(code: str):
    """3-letter (any case) -> 1-letter uppercase code (e.g. 'ala'/'Ala'/'ALA' -> 'A')."""
    return AA3_TO_AA1.get(code.upper())


# --- Physical properties: [Molecular Weight, Net Charge, Solvent Accessibility],
# same order as `amino_acids` above (20 rows; the 'X' row is derived at use site
# as the mean, since it isn't a real amino acid -- see model.py) ---
PHYSICAL_PROPERTIES = _DATA["physical_properties"]

# --- BLOSUM62 substitution matrix, 20x20, same amino-acid order as `amino_acids` ---
BLOSUM62_MATRIX = _DATA["blosum62"]

# --- Categorical vocabularies for domain/PTM/localization keyword assignment ---
VOCAB_DOMAIN = _DATA["vocab_domain"]
VOCAB_PTM = _DATA["vocab_ptm"]
VOCAB_LOCALIZATION = _DATA["vocab_localization"]

# --- UniProt feature-type classification helpers ---
LOCALIZATION_FEATURE_TYPES = _DATA["localization_feature_types"]
PTM_EXCLUDED_FEATURE_TYPES = _DATA["ptm_excluded_feature_types"]
DISULFIDE_BOND_TYPE = _DATA["disulfide_bond_type"]

# --- Salt bridge detection (3-letter uppercase residue names) ---
SALT_BRIDGE_ACIDIC_RESIDUES = set(_DATA["salt_bridge_acidic_residues"])
SALT_BRIDGE_BASIC_RESIDUES = set(_DATA["salt_bridge_basic_residues"])

# --- Structural distance thresholds (Angstrom) ---
# Residue contacts: distance between side-chain centers of mass (Salamanca Viloria
# et al. 2017, Sci Rep 7:2838, optimal cutoff 5 A); see create_dataset.residue_node_coord
CONTACT_SC_COM_THRESHOLD_ANGSTROM = _DATA["contact_sc_com_threshold_angstrom"]
INTERFACE_SC_COM_THRESHOLD_ANGSTROM = _DATA["interface_sc_com_threshold_angstrom"]
# Salt bridges: any N/O pair of the two residues
SALT_BRIDGE_THRESHOLD_ANGSTROM = _DATA["salt_bridge_threshold_angstrom"]

# --- Sequence window around each mutation: WT residues pos-R .. pos+R (2R+1 tokens,
# mutated residue in the middle; protein_graph.sequence_window) ---
SEQUENCE_WINDOW_RADIUS = _DATA["sequence_window_radius"]
SEQUENCE_WINDOW_SIZE = 2 * SEQUENCE_WINDOW_RADIUS + 1

# --- Residue graph around each mutation (protein_graph.py) ---
# UniProt single-residue / site feature types encoded as a multi-hot per node
# (any other site type goes to an extra "other site" column)
GRAPH_SITE_TYPES = _DATA["graph_site_types"]
# Chemical type of a modification, from its UniProt description (case-insensitive
# substring match; a site may get several). Only for these feature types: e.g.
# "Phosphoserine" -> Phosphorylation, "Sulfotyrosine" -> Sulfation,
# "N-linked (GlcNAc...) asparagine" -> N-Glycosylation
GRAPH_MODIFICATION_FEATURE_TYPES = _DATA["graph_modification_feature_types"]
GRAPH_MODIFICATION_KEYWORDS = _DATA["graph_modification_keywords"]  # {type: [keywords]}, order = node feature columns
GRAPH_MAX_HOPS = _DATA["graph_max_hops"]            # neighbourhood radius, in contact-graph hops
GRAPH_MAX_NODES = _DATA["graph_max_nodes"]          # cap per neighbourhood (closest hops first)
GRAPH_SEQ_OFFSET_CLIP = _DATA["graph_seq_offset_clip"]  # |sequence offset| buckets beyond this are merged

# --- Proteins (with their whole homology cluster) always held out in the TEST split:
# the case-study receptors (FSHR, TSHR, ADRB2), so no analysis of them -- binary
# validation, concept clustering (valid_cluster.py) -- runs on variants seen in training ---
PROTEINS_OF_INTEREST = _DATA["proteins_of_interest"]
