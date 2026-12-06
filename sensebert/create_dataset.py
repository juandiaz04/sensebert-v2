#!/usr/bin/env python3
"""
create_dataset.py
===========================================================================
Pipeline for collection of protein data from UniProt, extraction of 3D structural features, and generation of ESM embeddings. A protein or protein family may be defined to start the data collection process. The pipeline is designed to be robust, handling API failures and ensuring data integrity through partial saves.
This pipeline is divided into three main parts:
1. Data Collection from UniProt: Retrieves protein IDs, features, and variation data.
2. 3D Structural Feature Extraction: Downloads PDB or AlphaFold structures and computes network centralities and salt bridge presence.
3. Embedding Generation via ESM: Generates embeddings for protein sequences using the ESM model

Usage:
-----
1. Data Collection:
```bash
python create_dataset.py --initial-protein <UNIPROT_ID> --model-location <ESM_MODEL_PATH> --dms-input <DMS_INPUT_FILE> --dms-output <OUTPUT_DIRECTORY> [--offset-idx <OFFSET>] [--mutation-col <MUTATION_COLUMN>]
```
Ctrl + C to advance to the next step (Embedding Generation). The script will save partial progress to avoid data loss.

2. Embedding Generation:
Ctrl + C to interrupt the process at any time. The script will save partial progress to avoid data loss.

Author: Juan Díaz Lara, Alejandro Rodríguez González, Ernestina Menasalvas Ruiz, Paloma Tejera Nevado
Contact: juan.diaz.lara@alumnos.upm.es
Groups: Medical Data Analytics Laboratory (MEDAL), Universidad Politécnica de Madrid (UPM)
License: MIT License
Version: 1.0
Maintainer: Juan Díaz Lara
"""

import argparse
import glob
import json
import os
import pathlib
import random
import re
import time
import io
from collections import Counter
import esm
import numpy as np
import pandas as pd
import requests
from sensebert import http_cache
import torch
import networkx as nx
from Bio.Blast import NCBIWWW, NCBIXML
from Bio.PDB import PDBParser
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from pathlib import Path

from sensebert.constants import (
    aa3_to_1, AMINO_ACIDS, LOCALIZATION_FEATURE_TYPES, PTM_EXCLUDED_FEATURE_TYPES,
    DISULFIDE_BOND_TYPE, SALT_BRIDGE_ACIDIC_RESIDUES, SALT_BRIDGE_BASIC_RESIDUES,
    CONTACT_SC_COM_THRESHOLD_ANGSTROM, INTERFACE_SC_COM_THRESHOLD_ANGSTROM,
    SALT_BRIDGE_THRESHOLD_ANGSTROM,
)
# Per-residue 3D rule and sequence window shared with the rest of the pipeline (protein_graph.py)
from sensebert.protein_graph import residue_3d_values, sequence_window as build_sequence_window


# =========================================================================
# PART 1: DATA COLLECTION FROM UNIPROT
# =========================================================================

# Only reviewed (Swiss-Prot) entries: unreviewed (TrEMBL) human entries -- fragments,
# cDNA-derived and Ensembl-derived sequences -- almost never have variants in the EBI
# Proteins API (empty feature list or HTTP 404), and used to be most of the queue.
UNIPROT_HUMAN_REVIEWED = "reviewed:true AND organism_id:9606"
# Text file inside the partitions folder (not *.pkl, so Stage 2 ignores it)
EMPTY_PROTEINS_LEDGER = "empty_proteins.txt"


def get_all_reviewed_human_proteins(seed=None):
    """
    Retrieves the accessions of ALL reviewed human proteins (~20k) in one request, shuffled.
    Replaces the old keyword search (10 keywords x the same top-500 results each time),
    which kept returning the same proteins over and over once the family queue was empty.
    Args:
        seed (int | None): Seed for the shuffle (None = different order each run).
    Returns:
        list: Shuffled UniProt accessions ([] if the request failed).
    """
    url = f"https://rest.uniprot.org/uniprotkb/stream?query={UNIPROT_HUMAN_REVIEWED}&format=list"
    try:
        res = http_cache.get(url, timeout=(10, 120))
        if res.status_code == 200:
            ids = [line.strip() for line in res.text.splitlines() if line.strip()]
            random.Random(seed).shuffle(ids)
            return ids
        print(f"⚠️ Reviewed-proteome download failed: HTTP {res.status_code}")
    except Exception as e:
        print(f"⚠️ Reviewed-proteome download failed: {type(e).__name__}: {e}")
    return []

def get_similar_proteins_uniprot(uniprot_id, limit=50):
    """
    Retrieves a list of similar protein IDs based on UniProt ID and UniProtKB cross-references.
    Args:
        uniprot_id (str): The UniProt protein ID to search for similar proteins.
        limit (int): Maximum number of similar protein IDs to retrieve (default: 50).
    Returns:
        list: A list of similar UniProt protein IDs.
    """
    url_info = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json"
    similar_ids = []
    try:
        res = http_cache.get(url_info)
        if res.status_code != 200: return []
        data = res.json()
        interpro_ids = []
        for xref in data.get('uniProtKBCrossReferences', []):
            if xref.get('database') == 'InterPro':
                interpro_ids.append(xref.get('id'))
        if interpro_ids:
            ipr = interpro_ids[0]
            search_url = f"https://rest.uniprot.org/uniprotkb/search?query=xref:interpro:{ipr} AND {UNIPROT_HUMAN_REVIEWED}&format=json&size={limit}"
            s_res = http_cache.get(search_url)
            if s_res.status_code == 200:
                similar_ids = [e['primaryAccession'] for e in s_res.json()['results']]
        if not similar_ids:
            prot_name = data.get('proteinDescription', {}).get('recommendedName', {}).get('fullName', {}).get('value', '')
            query_name = prot_name.split()[-1] if prot_name else "receptor"
            search_url = f"https://rest.uniprot.org/uniprotkb/search?query={query_name} AND {UNIPROT_HUMAN_REVIEWED}&format=json&size={limit}"
            s_res = http_cache.get(search_url)
            if s_res.status_code == 200:
                similar_ids = [e['primaryAccession'] for e in s_res.json()['results']]
    except Exception as e:
        print(f"⚠️ Error in search: {e}")
    return similar_ids

def download_uniprot_features(uniprot_id):
    """
    Downloads feature information for a given UniProt protein ID.
    Args:
        uniprot_id (str): The UniProt protein ID to download features for.
    Returns:
        list: A list of dictionaries containing feature information.
    """
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json"
    try:
        response = http_cache.get(url, timeout=10)
    except Exception: return None
    
    domains, ptms, localizations = [], [], []
    if response.status_code == 200:
        data = response.json()
        features = data.get('features', [])
        for f in features:
            if f["location"]["start"] != f["location"]["end"]:
                if f['type'] in LOCALIZATION_FEATURE_TYPES:
                    localizations.append((f["type"], f["description"], f["location"]["start"]["value"], f["location"]["end"]["value"]))
                elif f['type'] == "Topological domain" and f["description"] in LOCALIZATION_FEATURE_TYPES:
                    localizations.append((f["description"], f["description"], f["location"]["start"]["value"], f["location"]["end"]["value"]))
                elif f['type'] == DISULFIDE_BOND_TYPE:
                    ptms.append((f["type"], f["description"], f["location"]["start"]["value"], f["location"]["end"]["value"]))
                else:
                    domains.append(f)
            elif f['type'] not in PTM_EXCLUDED_FEATURE_TYPES:
                ptms.append((f["type"], f["description"], f["location"]["start"]["value"], f["location"]["end"]["value"]))
        rows = []
        for loc in localizations:
            rows.append({"Protein_ID": uniprot_id, "General_type": "Localization", "Feature": loc[0], "Description": loc[1], "Start": loc[2], "End": loc[3]})
        for ptm in ptms:
            rows.append({"Protein_ID": uniprot_id, "General_type": "PTM", "Feature": ptm[0], "Description": ptm[1], "Start": ptm[2], "End": ptm[3]})
        for dom in domains:
            rows.append({"Protein_ID": uniprot_id, "General_type": "Domain", "Feature": dom['type'], "Description": dom['description'], "Start": dom['location']['start']['value'], "End": dom['location']['end']['value']})
        return rows
    return None


# Protein-level HGVS in the EBI Proteins API 'locations' entries: p.Leu3Pro, p.S2R, p.(Leu3Pro)
_AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
    "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
    "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}
_HGVS_P_RE = re.compile(r"^p\.\(?([A-Z][a-z]{2}|[A-Z])(\d+)([A-Z][a-z]{2}|[A-Z])\)?$")


def protein_change(v, full_sequence):
    """
    Reads the amino acid change of a variant from its protein-level HGVS ('p.')
    entries in v['locations'].
    begin/wildType/mutatedType are NOT trusted: for some records they hold the
    coding-DNA change instead of the protein one (e.g. 'c.6C>A' -> begin=6, C->A,
    while the variant is 'p.S2R'). 'locations' always has the nucleotide entry plus
    the one-letter and/or three-letter protein notation, in any order, so every
    entry is checked and the first one consistent with the canonical sequence wins
    (several 'p.' entries from different transcripts may disagree on the position).
    Args:
        v (dict): A variant feature from the EBI Proteins API.
        full_sequence (str): The canonical UniProt sequence.
    Returns:
        tuple: (wt_aa, position, mut_aa, reason). reason is None if the variant is
        valid; otherwise one of "no_protein_hgvs", "not_missense", "wt_mismatch".
    """
    candidates = []
    for loc in v.get("locations", []) or []:
        m = _HGVS_P_RE.match(str(loc.get("loc", "")).strip())
        if m:
            wt, pos, mut = m.groups()
            candidates.append((_AA3_TO_1.get(wt, wt), int(pos), _AA3_TO_1.get(mut, mut)))
    if not candidates:
        return None, None, None, "no_protein_hgvs"

    reason = "wt_mismatch"
    for wt, pos, mut in candidates:
        if wt not in AMINO_ACIDS or mut not in AMINO_ACIDS or wt == mut:
            reason = "not_missense"  # e.g. p.Ser2Ter
            continue
        if 1 <= pos <= len(full_sequence) and full_sequence[pos - 1] == wt:
            return wt, pos, mut, None
    return None, None, None, reason


def _parse_structure_rows(structure_data):
    """UniProt feature rows with integer Start/End; rows with an unknown position
    (start/end value None or '?') are dropped instead of making int() fail for every
    variant of the protein."""
    parsed = []
    for row in structure_data:
        try:
            parsed.append({**row, "Start": int(row["Start"]), "End": int(row["End"])})
        except (TypeError, ValueError, KeyError):
            continue
    return parsed


def download_variation_data(uniprot_id):
    """
    Downloads variation data for a given UniProt protein ID, including missense mutations and their effects.
    Returns:
        list | None: The variant rows ([] if the protein has no usable variants or the
        API has no entry for it -- definitive, not retried), or None on a TRANSIENT
        failure (network error, timeout, HTTP 429 / 5xx, unreadable response) worth retrying.
    """
    url = f"https://www.ebi.ac.uk/proteins/api/variation/{uniprot_id}"
    headers = {"Accept": "application/json"}
    try:
        # (connect, read) timeout: the read one is the max wait between bytes, so
        # large proteins whose response takes a while to start are not cut off
        response = http_cache.get(url, headers=headers, timeout=(10, 60))
    except Exception as e:
        print(f"  [{uniprot_id}] variation API error: {type(e).__name__}")
        return None
    if response.status_code in (400, 404):
        # The API has no entry for this accession (obsolete / not covered): retrying is useless
        print(f"  [{uniprot_id}] variation API: HTTP {response.status_code} (no entry)")
        return []
    if response.status_code != 200:
        print(f"  [{uniprot_id}] variation API: HTTP {response.status_code}")
        return None
    try:
        data = response.json()
    except ValueError:
        print(f"  [{uniprot_id}] variation API: unreadable JSON")
        return None
    if "sequence" not in data:
        print(f"  [{uniprot_id}] variation API: no sequence in the response")
        return []
    full_sequence = data["sequence"]
    structure_data = download_uniprot_features(uniprot_id)
    # None = the UniProt feature fetch failed (PTMs unknown -> distance NaN);
    # [] = fetch worked but nothing annotated (no PTM -> distance stays inf).
    features_unknown = structure_data is None
    structure_data = _parse_structure_rows(structure_data or [])
    variations = []
    n_missense = 0
    skip_reasons = Counter()
    for v in data.get("features", []):
        try:
            if v.get("consequenceType") == "missense":
                n_missense += 1
                # Change read from the protein-level HGVS in 'locations' (see protein_change),
                # keeping only variants consistent with the canonical sequence. Drops entries
                # mapped to another isoform / sequence version and those with no protein
                # notation, which would otherwise reach every downstream step with wrong positions.
                wt_aa, v_begin, mut_aa, reason = protein_change(v, full_sequence)
                if reason:
                    skip_reasons[reason] += 1
                    continue
                nomenclature = f"{wt_aa}{v_begin}{mut_aa}"
                effect = None
                clin_sigs = v.get("clinicalSignificances", [])
                associations = v.get("association", []) 
                phenotypes = [a.get("name") for a in associations if a.get("name")]
                if clin_sigs:
                    sig_type = clin_sigs[0].get("type", "")
                    if sig_type in ["Pathogenic", "Likely pathogenic"]: effect = 1
                    elif sig_type in ["Benign", "Likely benign"]: effect = 0
                if effect is None:
                    pop_observations = v.get("populationObservations", [])
                    for obs in pop_observations:
                        if obs.get("source") in ["gnomAD", "1000Genomes"]:
                            try:
                                freq = float(obs.get("frequency", 0.0))
                                if freq > 0.001:
                                    effect = 0
                                    break
                            except (ValueError, TypeError): continue
                distance_to_ptm = float('inf')
                current_ptm, current_domain, current_loc = None, None, None
                for row in structure_data:
                    r_start, r_end = row["Start"], row["End"]  # already int (_parse_structure_rows)
                    if row["General_type"] == "PTM" and row["Feature"] != DISULFIDE_BOND_TYPE:
                        if r_start <= v_begin <= r_end:
                            distance_to_ptm = 0 
                            current_ptm = f"{row['Feature']}: {row['Description']}"
                        else:
                            new_distance = min(abs(v_begin - r_start), abs(v_begin - r_end))
                            if new_distance < distance_to_ptm:
                                distance_to_ptm = new_distance
                                current_ptm = f"{row['Feature']}: {row['Description']}"
                    if row["General_type"] == "Domain" and r_start <= v_begin <= r_end:
                        current_domain = f"{row['Feature']}: {row['Description']}"
                    if row["General_type"] == "Localization" and r_start <= v_begin <= r_end:
                        current_loc = f"{row['Feature']}: {row['Description']}"
                if features_unknown:
                    distance_to_ptm = float('nan')
                # Symmetric +-SEQUENCE_WINDOW_RADIUS window, mutated residue in the middle
                sequence_window = build_sequence_window(full_sequence, v_begin)
                variations.append({
                    "Protein_ID": uniprot_id, "Sequence_Window": sequence_window, "Nomenclature": nomenclature,
                    "Effect": effect, "Phenotypes": phenotypes, "Nearest_PTM": current_ptm,
                    "Distance_to_Nearest_PTM": distance_to_ptm, "Domain_Affected": current_domain, "Localization_Affected": current_loc,
                    "Residue_Position": v_begin
                })
        except Exception as e:
            # Reported instead of silently swallowed (it used to hide whole proteins)
            skip_reasons[f"error:{type(e).__name__}"] += 1
            continue
    if n_missense:
        msg = f"  [{uniprot_id}] missense={n_missense} kept={len(variations)}"
        if skip_reasons:
            msg += f" skipped={dict(skip_reasons)}"
        print(msg)
    return variations

def run_data_collection(initial_protein, output_dir):
    """
    From a protein of interest, this function collects data from similar proteins and other diverse proteins to enrich the dataset.
    Args:
        initial_protein (str): The UniProt ID of the initial protein to start the data collection.
        output_dir (str): The directory where the collected data will be saved as .pkl files.
    Returns:
        None
    Saves the collected data in partial .pkl files in the specified output directory to avoid data loss during long-running processes.
    """
    processed_ids = set()
    output_path = pathlib.Path(output_dir)
    # Proteins that were downloaded but yielded no usable variants leave no rows in the
    # partitions, so they are recorded here instead -- otherwise every re-run downloaded
    # them again (thousands of them) before reaching Stage 2.
    empty_ledger = output_path / EMPTY_PROTEINS_LEDGER
    if empty_ledger.exists():
        processed_ids.update(line.strip() for line in empty_ledger.read_text().splitlines() if line.strip())

    if output_path.exists() and output_path.is_dir():
        pkl_files = glob.glob(os.path.join(output_path, "*.pkl"))
        if pkl_files:
            print(f"🔍 Scanning existing cache in '{output_path}' to avoid redundancies...")
            for f in pkl_files:
                try:
                    df_exist = pd.read_pickle(f)
                    if "Protein_ID" in df_exist.columns:
                        processed_ids.update(df_exist["Protein_ID"].unique())
                except Exception: continue
        print(f"✅ Found {len(processed_ids)} proteins already processed. Omitting them.")

    cola_familia = [initial_protein]
    cola_similares, cola_diversa, all_rows = [], [], []
    diverse_loaded = False  # the whole reviewed human proteome is queued once, then the run ends
    MAX_PROTEINS = 100000
    MAX_FETCH_ATTEMPTS = 3
    failed_attempts = {}

    # Kept open for the whole loop (closed in the finally below): a bar created inside a
    # `with open(...)` block silently disabled itself once the file was closed.
    f_log = open(LOG_FILE, "w")
    pbar = tqdm(total=MAX_PROTEINS, initial=min(len(processed_ids), MAX_PROTEINS), desc="Total Proteins Processed", unit="protein", file=f_log, mininterval=300.0) # Write every 5 minutes to avoid log file saturation

    try:
        while len(processed_ids) < MAX_PROTEINS:
            if cola_familia: uid = cola_familia.pop(0); tipo_busqueda = "FAMILY"
            elif cola_similares: uid = cola_similares.pop(0); tipo_busqueda = "SIMILAR"
            elif cola_diversa: uid = cola_diversa.pop(0); tipo_busqueda = "DIVERSE"
            elif not diverse_loaded:
                all_reviewed = get_all_reviewed_human_proteins()
                if not all_reviewed:
                    time.sleep(60)  # UniProt unreachable: try again
                    continue
                cola_diversa.extend(p for p in all_reviewed if p not in processed_ids)
                diverse_loaded = True
                print(f"📋 Queued {len(cola_diversa)} reviewed human proteins not processed yet")
                continue
            else:
                print("✅ Every reviewed human protein has been processed.")
                break
            if uid in processed_ids: continue

            print(f"🚀 Processing [{tipo_busqueda}]: {uid}...")
            features = download_variation_data(uid)
            if features is None:
                # Transient failure (network, timeout, 429/5xx): the protein goes back to the
                # end of the queue and is given up after MAX_FETCH_ATTEMPTS. Before, failed or
                # empty proteins were never marked as processed and were re-downloaded every
                # time they came up again (some ~1900 times).
                failed_attempts[uid] = failed_attempts.get(uid, 0) + 1
                if failed_attempts[uid] >= MAX_FETCH_ATTEMPTS:
                    print(f"  [{uid}] giving up after {MAX_FETCH_ATTEMPTS} failed attempts")
                    processed_ids.add(uid)
                else:
                    cola_diversa.append(uid)
            else:
                # Marked as processed whether or not it yields usable variants
                processed_ids.add(uid)
                valid_features = [f for f in features if f['Effect'] is not None]
                if valid_features:
                    all_rows.extend(valid_features)
                    pbar.update(1)
                    if len(cola_familia) < 100:
                        parientes = get_similar_proteins_uniprot(uid, limit=50)
                        cola_familia.extend([p for p in parientes if p not in processed_ids])
                else:
                    os.makedirs(output_path, exist_ok=True)
                    with open(empty_ledger, "a") as f_empty:
                        f_empty.write(f"{uid}\n")

            if len(processed_ids) % 50 == 0 and all_rows:
                os.makedirs(output_path, exist_ok=True)
                part_file = output_path / f"part_{int(time.time())}.pkl"
                pd.DataFrame(all_rows).to_pickle(part_file)
                print(f"💾 Guardado parcial de seguridad: {part_file}")
                all_rows = [] 
            time.sleep(1.0)
            
    except KeyboardInterrupt:
        print("\nUser interruption. Saving partial progress...")
        
    finally:
        if all_rows:
            os.makedirs(output_path, exist_ok=True)
            part_file = output_path / f"part_final_{int(time.time())}.pkl"
            pd.DataFrame(all_rows).to_pickle(part_file)
            print(f"!Final progress successfully saved to {part_file}!")
        else:
            print("No data to save in this session.")
        pbar.close()
        f_log.close()


# =========================================================================
# 3D STRUCTURAL FEATURE EXTRACTION MODULE (API-Driven & Robust)
# =========================================================================

# In this part, the protein and interacting partners are represented as a graph and the interaction network for each residue is analyzed
# The features extracted are: closeness centrality, betweenness centrality, and salt bridge presence (or interface presence for complexes).
# These features will be concatenated with the physicochemical features of the wild-type residue

def get_best_complex_pdb_by_uniprot(uniprot_id):
    """
    Searches for the most reliable PDB complex structure for a given UniProt ID

    Args:
    uniprot_id (str): The UniProt protein ID to search for the best complex structure.
    Returns:
    dict: A dictionary containing the best PDB ID, the PDB string, and the receptor chain ID.
    If no suitable complex structure is found, returns None.
    """
    clean_uid = str(uniprot_id).split('-')[0].strip()
    api_url = f"https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/{clean_uid}"
    
    try:
        response = http_cache.get(api_url, timeout=10)
        if response.status_code != 200: return None
        
        data = response.json()
        structures = data.get(clean_uid, [])
        
        best_pdb_id = None
        receptor_chain = None
        
        for struct in structures:
            pdb_id = struct.get("pdb_id")
            summary_url = f"https://www.ebi.ac.uk/pdbe/api/pdb/entry/summary/{pdb_id}"
            sum_res = http_cache.get(summary_url, timeout=10)
            
            if sum_res.status_code == 200:
                summary_data = sum_res.json().get(pdb_id, [{}])[0]
                number_of_entities = summary_data.get("number_of_protein_entities", 0)
                if number_of_entities > 1:
                    best_pdb_id = pdb_id
                    receptor_chain = struct.get("chain_id")
                    break
        
        if not best_pdb_id and structures:
            best_pdb_id = structures[0].get("pdb_id")
            receptor_chain = structures[0].get("chain_id")

        if not best_pdb_id: return None

        pdb_download_url = f"https://files.rcsb.org/download/{best_pdb_id.upper()}.pdb"
        pdb_res = http_cache.get(pdb_download_url, timeout=15)
        if pdb_res.status_code == 200:
            return {
                "pdb_id": best_pdb_id,
                "pdb_string": pdb_res.text,
                "receptor_chain": receptor_chain
            }
            
    except Exception: return None
    return None

BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}


def residue_node_coord(res):
    """Point that represents a residue in every contact graph of the pipeline: the
    mass-weighted center of the side-chain heavy atoms (everything but N, CA, C, O, OXT;
    CB included), as in Salamanca Viloria et al. 2017 (Sci Rep 7:2838), so contacts
    reflect side-chain orientation instead of CA-CA proximity.
    The paper drops glycines from the network; here glycine -- and any residue whose
    side chain is not modeled (truncated in crystal structures) -- falls back to its CA,
    so mutations at those positions keep a structural neighbourhood.
    Returns the coordinate (np.ndarray [3]), or None if the residue has no CA."""
    ca_atom = next((a for a in res if str(a.get_id()).strip().upper() == "CA"), None)
    if ca_atom is None:
        return None
    side = [a for a in res
            if str(a.get_id()).strip().upper() not in BACKBONE_ATOMS
            and str(a.element).strip().upper() not in {"H", "D"}]
    if not side:
        return ca_atom.get_coord()
    masses = np.array([a.mass for a in side], dtype=np.float64)
    coords = np.array([a.get_coord() for a in side], dtype=np.float64)
    return (masses[:, None] * coords).sum(0) / masses.sum()


def is_sequence_neighbor(res_a, res_b):
    """True for residues i, i+1 of the same chain. Every contact graph links them
    regardless of the side-chain distance: with side-chain centers of mass at 5 A a
    single static structure is very sparse (about half the residues isolated), and the
    backbone link keeps it connected. Gaps in the modeled chain are not bridged."""
    return (res_a.get_parent().id == res_b.get_parent().id
            and abs(res_a.id[1] - res_b.id[1]) == 1)


def extract_3d_protein_protein_interface(uniprot_id, pdb_string, receptor_chain_id="A"):
    """
    Calculates the 3D protein-protein interface by mapping dynamically to multimolecular complexes, and the topology of the mutation site inside the graph network.
    Args:
    uniprot_id (str): The UniProt protein ID for which to extract the 3D structural features.
    pdb_string (str): The PDB string of the protein structure.
    receptor_chain_id (str): The chain ID of the receptor protein in the complex (default: "A").

    Returns:
    dict: A dictionary containing the 3D structural features for each residue in the receptor protein (closeness, centrality betweeness and interface features).
    """
    try:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(uniprot_id, io.StringIO(pdb_string))
        model = structure[0]
        
        receptor_residues = []
        receptor_coords = []
        ligand_residues = []
        ligand_coords = []
        
        target_receptor_chain = str(receptor_chain_id).strip().upper()
        
        for chain in model:
            chain_id = str(chain.id).strip().upper()
            for res in chain:
                if res.id[0] == " ":
                    node_coord = residue_node_coord(res)
                    if node_coord is not None:
                        if chain_id == target_receptor_chain:
                            receptor_residues.append(res)
                            receptor_coords.append(node_coord)
                        else:
                            ligand_residues.append(res)
                            ligand_coords.append(node_coord)
                            
        num_rec = len(receptor_coords)
        num_lig = len(ligand_coords)
        
        if num_rec == 0: return None
        if num_lig == 0: return None # If no ligand is present, the interface cannot be calculated

        G = nx.Graph()
        for i in range(num_rec): G.add_node(i, type="receptor")
        for i in range(num_lig): G.add_node(num_rec + i, type="ligand")
            
        all_coords = np.array(receptor_coords + ligand_coords)
        all_residues = receptor_residues + ligand_residues
        total_nodes = len(all_coords)
        
        threshold_intra = CONTACT_SC_COM_THRESHOLD_ANGSTROM
        threshold_inter = INTERFACE_SC_COM_THRESHOLD_ANGSTROM
        is_interface = np.zeros(num_rec)
        
        for i in range(total_nodes):
            for j in range(i + 1, total_nodes):
                dist = np.linalg.norm(all_coords[i] - all_coords[j])
                if i < num_rec and j < num_rec:
                    if dist <= threshold_intra or is_sequence_neighbor(all_residues[i], all_residues[j]):
                        G.add_edge(i, j, weight=1.0 / (dist + 1e-5))
                elif (i < num_rec and j >= num_rec) or (i >= num_rec and j < num_rec):
                    if dist <= threshold_inter:
                        G.add_edge(i, j, weight=1.0)
                        rec_idx = i if i < num_rec else j
                        is_interface[rec_idx] = 1
                else:
                    if dist <= threshold_intra or is_sequence_neighbor(all_residues[i], all_residues[j]):
                        G.add_edge(i, j, weight=1.0 / (dist + 1e-5))

        closeness = nx.closeness_centrality(G)
        k_sample = min(50, total_nodes)
        betweenness = nx.betweenness_centrality(G, k=k_sample, seed=42)
        
        struct_features = {}
        for i, r in enumerate(receptor_residues):
            res_pos = r.id[1]
            struct_features[res_pos] = {
                "closeness_3d": float(closeness[i]),
                "betweenness_3d": float(betweenness[i]),
                "is_interface": int(is_interface[i]),
                "resname_3d": str(r.get_resname()).strip().upper(),
                # For the residue graph (protein_graph.py): side-chain center of mass
                # (residue_node_coord); experimental B-factors are not pLDDT, so no
                # confidence value for a complex
                "sc_com": tuple(float(c) for c in receptor_coords[i]),
                "plddt": float("nan"),
            }
        return struct_features
    except Exception: return None

def fetch_alphafold_pdb(uniprot_id):
    """PDB text of the AlphaFold DB model of the CANONICAL UniProt sequence
    (entry AF-<accession>-F1), or None.
    The prediction API can list several models for one accession -- isoforms
    (AF-<acc>-2-F1, ...) and, for proteins longer than AlphaFold DB's limit, ONLY
    isoforms (e.g. P15822: canonical 2718 aa, the API returns isoforms -2 and -3).
    Taking the first entry blindly gave an isoform's structure, numbered differently
    from the canonical positions every other feature uses; so only the canonical
    entry is accepted, and its absence means "no AlphaFold structure".
    Single source for create_dataset.py and foldx_features.py.
    """
    clean_uid = str(uniprot_id).split('-')[0].strip()
    canonical_id = f"AF-{clean_uid}-F1"
    try:
        api_res = http_cache.get(f"https://alphafold.ebi.ac.uk/api/prediction/{clean_uid}", timeout=10)
        if api_res.status_code == 200:
            entries = api_res.json() or []
            canonical = next((e for e in entries if e.get("entryId") == canonical_id), None)
            if canonical is None:
                if entries:
                    print(f"  [{clean_uid}] AlphaFold DB has no model of the canonical sequence "
                          f"(only {[e.get('entryId') for e in entries]}) -- no AlphaFold structure")
                return None
            pdb_res = http_cache.get(canonical.get("pdbUrl"), timeout=30)
            if pdb_res.status_code == 200:
                return pdb_res.text
        # API unreachable / model download failed: try the canonical file directly
        fallback_res = http_cache.get(f"https://alphafold.ebi.ac.uk/files/{canonical_id}-model_v4.pdb", timeout=30)
        if fallback_res.status_code == 200:
            return fallback_res.text
    except Exception:
        pass
    return None


def extract_3d_structural_features(uniprot_id):
    """
    Downloads AlphaFold structure and calculates PRN Monomeric Centralities & Salt Bridges.
    Args:
    uniprot_id (str): The UniProt protein ID for which to extract the 3D structural features.
    Returns:
        dict: A dictionary containing the 3D structural features for each residue in the receptor protein.
    If no suitable structure is found or an error occurs, returns None.
    """
    clean_uid = str(uniprot_id).split('-')[0].strip()
    pdb_string = fetch_alphafold_pdb(clean_uid)
    if not pdb_string: return None

    try:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(clean_uid, io.StringIO(pdb_string))
        residues, node_coords, ca_bfactors = [], [], []

        for model in structure:
            for chain in model:
                for res in chain:
                    if res.id[0] == " ":
                        node_coord = residue_node_coord(res)
                        if node_coord is not None:
                            residues.append(res)
                            node_coords.append(node_coord)
                            ca_bfactors.append(res["CA"].get_bfactor())  # AlphaFold stores pLDDT here

        if not residues or len(residues) < 2: return None
        node_coords = np.array(node_coords)
        num_residues = len(residues)
        
        G = nx.Graph()
        for i in range(num_residues): G.add_node(i)
        
        threshold = CONTACT_SC_COM_THRESHOLD_ANGSTROM
        for i in range(num_residues):
            for j in range(i + 1, num_residues):
                dist = np.linalg.norm(node_coords[i] - node_coords[j])
                if dist <= threshold or is_sequence_neighbor(residues[i], residues[j]):
                    G.add_edge(i, j, weight=1.0 / (dist + 1e-5))

        closeness = nx.closeness_centrality(G)
        k_sample = min(50, num_residues)
        betweenness = nx.betweenness_centrality(G, k=k_sample, seed=42)
        
        acidic, basic = SALT_BRIDGE_ACIDIC_RESIDUES, SALT_BRIDGE_BASIC_RESIDUES
        salt_bridges = np.zeros(num_residues)
        
        for i in range(num_residues):
            name_i = str(residues[i].get_resname()).strip().upper()
            if name_i in acidic or name_i in basic:
                atoms_i = [a for a in residues[i] if str(a.element).strip().upper() in {"N", "O"}]
                for j in range(num_residues):
                    if i == j: continue
                    name_j = str(residues[j].get_resname()).strip().upper()
                    if (name_i in acidic and name_j in basic) or (name_i in basic and name_j in acidic):
                        atoms_j = [a for a in residues[j] if str(a.element).strip().upper() in {"N", "O"}]
                        found_bridge = False
                        for at_i in atoms_i:
                            for at_j in atoms_j:
                                if np.linalg.norm(at_i.get_coord() - at_j.get_coord()) <= SALT_BRIDGE_THRESHOLD_ANGSTROM:
                                    salt_bridges[i] = 1
                                    found_bridge = True
                                    break
                            if found_bridge: break
                            
        struct_features = {}
        for i, r in enumerate(residues):
            res_pos = r.id[1]
            struct_features[res_pos] = {
                "closeness_3d": float(closeness[i]),
                "betweenness_3d": float(betweenness[i]),
                "salt_bridge_3d": int(salt_bridges[i]),
                "resname_3d": str(r.get_resname()).strip().upper(),
                # For the residue graph (protein_graph.py): side-chain center of mass
                "sc_com": tuple(float(c) for c in node_coords[i]),
                "plddt": float(ca_bfactors[i]),
            }
        return struct_features
    except Exception: return None


# -------------------------------------------------------------------------
# Structure selection: ONE criterion, shared by every script
# -------------------------------------------------------------------------
# The structure a protein's 3D features come from is decided once here and stored
# per row in the 'structure_source' column, so foldx_features.py, the PTM-graph
# scan and predict.py / predict_full_protein.py all use exactly the same one:
#   "complex:<PDB_ID>:<CHAIN>"  real PDB complex (the best one from PDBe), only if at
#                               least STRUCTURE_MATCH_THRESHOLD of the protein's
#                               mutations find their WT residue at that position;
#   "alphafold"                 AlphaFold DB monomer otherwise;
#   NaN / None                  no structure available.
STRUCTURE_MATCH_THRESHOLD = 0.80
ALPHAFOLD_SOURCE = "alphafold"

# Every column produced by run_embeddings (also what a resumed run recovers)
# ESM's maximum input length in residues (1024 tokens minus <cls>/<eos>)
ESM_MAX_RESIDUES = 1022

EMBEDDING_STAGE_COLS = ['esm_embedding', 'esm_score', 'closeness_3d', 'betweenness_3d',
                        'salt_bridge_3d', 'is_interface_3d', 'structure_source']


def fetch_pdb_entry(pdb_id, receptor_chain):
    """Downloads a given PDB entry, in the same dict format as get_best_complex_pdb_by_uniprot."""
    try:
        pdb_res = http_cache.get(f"https://files.rcsb.org/download/{str(pdb_id).upper()}.pdb", timeout=15)
        if pdb_res.status_code == 200:
            return {"pdb_id": pdb_id, "pdb_string": pdb_res.text, "receptor_chain": receptor_chain}
    except Exception:
        pass
    return None


def choose_structure(uniprot_id, mutations, offset_idx=0):
    """The structure-selection criterion: the best PDBe complex is used only if at least
    STRUCTURE_MATCH_THRESHOLD of `mutations` find their WT amino acid at that position
    of the receptor chain (i.e. the complex numbering matches UniProt and covers the
    mutated region); otherwise the AlphaFold monomer.
    Args:
    uniprot_id (str): UniProt accession.
    mutations (list): ALL the protein's mutations in nomenclature format ("A123V";
    only the WT letter and the position are used).
    offset_idx (int): Position adjustment offset (create_dataset.py --offset-idx).
    Returns:
    (struct_map, uses_interface, structure_source) -- struct_map as returned by
    extract_3d_protein_protein_interface / extract_3d_structural_features (or None).
    """
    complex_data = get_best_complex_pdb_by_uniprot(uniprot_id)
    struct_map = (
        extract_3d_protein_protein_interface(uniprot_id, complex_data['pdb_string'], complex_data['receptor_chain'])
        if complex_data else None
    )
    if struct_map and mutations:
        matches = 0
        for m_str in mutations:
            m_str = str(m_str).strip()
            num_match = re.search(r'\d+', m_str)
            if not num_match:
                continue
            pos = int(num_match.group()) - offset_idx
            if pos in struct_map and (aa3_to_1(struct_map[pos].get("resname_3d", "")) or "X") == m_str[0]:
                matches += 1
        if matches / len(mutations) >= STRUCTURE_MATCH_THRESHOLD:
            return struct_map, True, f"complex:{complex_data['pdb_id']}:{complex_data['receptor_chain']}"

    struct_map = extract_3d_structural_features(uniprot_id)
    return struct_map, False, (ALPHAFOLD_SOURCE if struct_map else None)


def load_structure(uniprot_id, structure_source):
    """Rebuilds the struct_map for an ALREADY decided structure_source (see choose_structure).
    Returns (struct_map, uses_interface); (None, False) if there is no structure."""
    if not isinstance(structure_source, str):
        return None, False
    if structure_source == ALPHAFOLD_SOURCE:
        return extract_3d_structural_features(uniprot_id), False
    if structure_source.startswith("complex:"):
        _, pdb_id, chain = structure_source.split(":", 2)
        complex_data = fetch_pdb_entry(pdb_id, chain)
        if complex_data is None:
            return None, True
        return extract_3d_protein_protein_interface(uniprot_id, complex_data["pdb_string"], chain), True
    raise ValueError(f"Unknown structure_source: {structure_source!r}")


# =========================================================================
# PART 2: EMBEDDING GENERATION VIA ESM & 3D INJECTION
# =========================================================================

def create_parser():
    """
    Function for parsing of the command-line arguments, that defines the required and optional parameters for the script execution.
    Returns:
        argparse.ArgumentParser: The argument parser object with the defined arguments.
    """
    parser = argparse.ArgumentParser(description="Unified pipeline: gathering data and generating ESM embeddings.")
    parser.add_argument("--initial-protein", type=str, required=True, help="Initial UniProt Protein ID seed")
    parser.add_argument("--model-location", type=str, required=True, help="Local path to the ESM .pt file")
    parser.add_argument("--dms-input", type=pathlib.Path, required=True, help="Input partitions folder")
    parser.add_argument("--dms-output", type=pathlib.Path, required=True, help="Consolidated output file (.pkl)")
    parser.add_argument("--offset-idx", type=int, default=0, help="Position adjustment offset")
    parser.add_argument("--mutation-col", type=str, default="Nomenclature", help="Mutation column name")
    parser.add_argument("--skip-collection", action="store_true", help="Skip Stage 1 (UniProt data gathering) and go straight to embeddings over the existing --dms-input partitions")
    return parser

def fetch_full_sequence(protein_id):
    """
    Function for fetching the full amino acid sequence of a protein from UniProt.
    Args:
        protein_id (str): The UniProt protein ID.
    Returns:
        str: The amino acid sequence of the protein, or None if not found.
    """
    url = f"https://rest.uniprot.org/uniprotkb/{protein_id}.json"
    try:
        res = http_cache.get(url, timeout=10)
        if res.status_code == 200: return res.json().get('sequence', {}).get('value', None)
    except Exception: return None
    return None

def esm_metadata(model, model_location):
    """ESM model description stored in the dataset's DataFrame.attrs["esm"]: the
    representation layer used (always the last one) and its embedding dimension."""
    num_layers = model.num_layers
    return {
        "model": pathlib.Path(model_location).name,
        "num_layers": num_layers,
        "repr_layer": num_layers,
        "embed_dim": getattr(model, "embed_dim", None) or model.args.embed_dim,
    }


def esm_window(seq_len, pos):
    """The ESM input window for 1-based residue `pos` of a sequence of `seq_len`:
    the whole sequence if it fits (<= ESM_MAX_RESIDUES), otherwise ESM_MAX_RESIDUES
    residues centred on `pos` (shifted inwards at the ends). Shared with predict.py /
    predict_full_protein.py so inference sees the same context as training.
    Returns (start_w, end_w, pos_idx), pos_idx 0-based inside the window; pos_idx is
    out of [0, end_w - start_w) when `pos` is outside the sequence."""
    if seq_len <= ESM_MAX_RESIDUES:
        return 0, seq_len, pos - 1
    start_w = max(0, pos - ESM_MAX_RESIDUES // 2)
    end_w = min(seq_len, start_w + ESM_MAX_RESIDUES)
    if end_w - start_w < ESM_MAX_RESIDUES:
        start_w = max(0, end_w - ESM_MAX_RESIDUES)
    return start_w, end_w, (pos - start_w) - 1


def esm_residue_outputs(model, alphabet, sequence, positions, repr_layer, device):
    """{pos: (representation, logits)} (CPU tensors) for each 1-based position, each
    computed on its esm_window -- one ESM pass per distinct window. Positions outside
    the sequence are left out."""
    windows = {}
    for pos in positions:
        start_w, end_w, pos_idx = esm_window(len(sequence), pos)
        if 0 <= pos_idx < end_w - start_w:
            windows.setdefault((start_w, end_w), []).append((pos, pos_idx))
    batch_converter = alphabet.get_batch_converter()
    outputs = {}
    for (start_w, end_w), members in windows.items():
        _, _, batch_tokens = batch_converter([("protein", sequence[start_w:end_w])])
        with torch.inference_mode():
            results = model(batch_tokens.to(device), repr_layers=[repr_layer])
        full_repr = results["representations"][repr_layer][0].cpu()
        full_logits = results["logits"][0].cpu()
        for pos, pos_idx in members:
            # clone(): a view would keep the whole window tensor alive in memory
            outputs[pos] = (full_repr[pos_idx + 1].clone(), full_logits[pos_idx + 1].clone())  # +1: <cls> token
    return outputs


def chunk_matches(cached, expected, mutation_col):
    """True if a cached chunk holds exactly the (Protein_ID, mutation) rows of `expected`, in order."""
    keys = ['Protein_ID', mutation_col]
    if len(cached) != len(expected) or not set(keys) <= set(cached.columns):
        return False
    return cached[keys].reset_index(drop=True).equals(expected[keys].reset_index(drop=True))


def run_embeddings(args):
    """
    Function for generating ESM embeddings for protein sequences and extracting 3D structural features.
    Args:
        args (argparse.Namespace): The parsed command-line arguments containing model location, input/output paths, and other parameters.
    Adds the generated embeddings to the input matrix, and also manages the presence of null values of the different categories, thus creating the definitive input .pkl file.
    """
    print("Loading ESM model into memory...")
    model, alphabet = esm.pretrained.load_model_and_alphabet(args.model_location)
    for param in model.parameters(): param.requires_grad = False
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    print(f"Using device: {device}")
    # Last layer of whichever ESM model was given (33 only for esm2_t33 / esm1b / esm1v),
    # stored with the output as metadata so downstream scripts know what produced it
    esm_meta = esm_metadata(model, args.model_location)
    repr_layer = esm_meta["repr_layer"]
    print(f"ESM: {esm_meta['num_layers']} layers, {esm_meta['embed_dim']}-dim, using layer {repr_layer}")

    if args.dms_input.is_dir():
        print(f"📂 Partition directory detected: {args.dms_input}")
        pkl_files = sorted(glob.glob(os.path.join(args.dms_input, "*.pkl")))
        if not pkl_files: raise FileNotFoundError(f"❌ No .pkl files found inside: {args.dms_input}")
        df_full = pd.concat([pd.read_pickle(f) for f in pkl_files], ignore_index=True)
    else:
        print(f"📄 Processing unique input file: {args.dms_input}")
        df_full = pd.read_pickle(args.dms_input) if args.dms_input.suffix == '.pkl' else pd.read_csv(args.dms_input)
        
    total_rows = len(df_full)

    output_file = args.dms_output.with_suffix('.pkl')
    if output_file.exists():
        print(f"🔄 Output file '{output_file}' already exists. Attempting to recover completed calculations...")
        try:
            df_existing = pd.read_pickle(output_file)
            df_processed = df_existing.dropna(subset=['esm_embedding']).copy()
            # Outputs from older versions of this script stored PCA-reduced embeddings;
            # recovering those would mix them with full-dimensional ones from this run.
            esm_embed_dim = esm_meta["embed_dim"]
            if not df_processed.empty and len(df_processed['esm_embedding'].iloc[0]) != esm_embed_dim:
                print(f"⚠️ Existing output stores {len(df_processed['esm_embedding'].iloc[0])}-dim embeddings "
                      f"(ESM model gives {esm_embed_dim}) -- not recovering them, recomputing instead.")
                df_processed = df_processed.iloc[0:0]
            prev_layer = df_existing.attrs.get("esm", {}).get("repr_layer")
            if not df_processed.empty and prev_layer is not None and prev_layer != repr_layer:
                print(f"⚠️ Existing output used ESM layer {prev_layer} (now {repr_layer}) -- recomputing instead.")
                df_processed = df_processed.iloc[0:0]
            # The output's esm_score is already standardized; recovering it as if it were
            # raw standardized it a second time. Recover the raw score instead (outputs
            # without esm_score_raw cannot be recovered safely).
            if not df_processed.empty:
                if 'esm_score_raw' in df_processed.columns:
                    df_processed['esm_score'] = df_processed['esm_score_raw']
                else:
                    print("⚠️ Existing output has no 'esm_score_raw' column -- recomputing instead.")
                    df_processed = df_processed.iloc[0:0]
            if not df_processed.empty:
                print(f"✅ Found {len(df_processed)} already processed entries. Cleaning duplicates and aligning...")
                df_full = df_full.drop_duplicates(subset=['Protein_ID', args.mutation_col])
                df_processed = df_processed.drop_duplicates(subset=['Protein_ID', args.mutation_col])
                
                df_full = df_full.set_index(['Protein_ID', args.mutation_col])
                df_processed = df_processed.set_index(['Protein_ID', args.mutation_col])
                # DataFrame.update only fills columns that ALREADY exist in df_full -- the raw
                # partitions have none of these, so create them first (otherwise nothing,
                # not even the embeddings, was recovered). is_interface_3d / structure_source
                # included: leaving them out made recovered rows NaN there.
                recover_cols = [c for c in EMBEDDING_STAGE_COLS if c in df_processed.columns]
                for col in recover_cols:
                    if col not in df_full.columns:
                        df_full[col] = pd.Series(None, index=df_full.index, dtype=object)
                df_full.update(df_processed[recover_cols])
                df_full = df_full.reset_index()
                print(" -> 🔄 Dataset actualizado con éxito con el progreso recuperado.")
                del df_processed
                df_existing = None
        except Exception as e:
            print(f"⚠️ Could not merge existing output: {e}. Running fresh pipeline.")

    # Inputs to the per-protein structure decision (see choose_structure): all of each
    # protein's mutations, and the decisions already stored by a previous (resumed) run
    mutations_by_protein = df_full.groupby('Protein_ID')[args.mutation_col].apply(list).to_dict()
    structure_decisions = {}
    if 'structure_source' in df_full.columns:
        known = df_full.dropna(subset=['structure_source'])
        structure_decisions = dict(zip(known['Protein_ID'], known['structure_source']))

    chunk_size = 1000
    print(f"📊 Consolidated total dataset: {total_rows} rows. Processing blocks...")
    temp_dir = pathlib.Path("temp_esm_chunks")
    temp_dir.mkdir(exist_ok=True)

    try:
        for i in range(0, total_rows, chunk_size):
            chunk_file = temp_dir / f"chunk_{i}.pkl"
            df_chunk = df_full.iloc[i : i + chunk_size].copy()
            if chunk_file.exists():
                # Cached by row offset: only valid if it holds exactly these rows (new
                # partitions from Stage 1 or a different file order shift the offsets)
                if chunk_matches(pd.read_pickle(chunk_file), df_chunk, args.mutation_col):
                    continue
                print(f"⚠️ Stale {chunk_file.name} (rows no longer match the input) -- recomputing it.")
                chunk_file.unlink()
            for col in EMBEDDING_STAGE_COLS:
                if col not in df_chunk.columns: df_chunk[col] = None

            if df_chunk['esm_embedding'].notna().all():
                print(f"skip Block {i//chunk_size + 1} (100% processed)")
                df_chunk.to_pickle(chunk_file)
                continue

            unique_proteins = df_chunk['Protein_ID'].unique()

            batch_converter = alphabet.get_batch_converter()

            for prot_id in tqdm(unique_proteins, desc=f"Block {i//chunk_size + 1}"):
                full_seq = fetch_full_sequence(prot_id)
                if not full_seq:
                    continue
                
                sub_indices = df_chunk[df_chunk['Protein_ID'] == prot_id].index
                if len(sub_indices) == 0:
                    continue

                # 1. Structure selection (choose_structure), decided ONCE per protein over
                # ALL its mutations -- not per 1000-row chunk, which could give the same
                # protein different structures in different chunks -- and reused afterwards.
                if prot_id not in structure_decisions:
                    struct_map, uses_interface, structure_source = choose_structure(
                        prot_id, mutations_by_protein.get(prot_id, []), args.offset_idx
                    )
                    structure_decisions[prot_id] = structure_source
                else:
                    structure_source = structure_decisions[prot_id]
                    struct_map, uses_interface = load_structure(prot_id, structure_source)

                valid_muts = []
                for idx in sub_indices:
                    m_str = str(df_chunk.at[idx, args.mutation_col]).strip()
                    num_match = re.search(r'\d+', m_str)
                    if not num_match:
                        continue
                    pos = int(num_match.group()) - args.offset_idx
                    valid_muts.append((idx, m_str, pos))

                # 2. Agrupación por ventanas para proteínas largas (o ventana única si <= 1022)
                # Estructura de ventanas: (start_w, end_w) -> lista de (idx, mut_str, pos_idx_relativo)
                windows = {}
                seq_len = len(full_seq)

                for idx, mut_str, pos in valid_muts:
                    start_w, end_w, pos_idx = esm_window(seq_len, pos)

                    if not (0 <= pos_idx < (end_w - start_w)):
                        continue

                    win_key = (start_w, end_w)
                    if win_key not in windows:
                        windows[win_key] = []
                    windows[win_key].append((idx, mut_str, pos, pos_idx))

                # 3. Inferencia de ESM: Solo UNA pasada por ventana (para la inmensa mayoría será 1 por proteína)
                for (start_w, end_w), mut_list in windows.items():
                    sub_seq = full_seq[start_w:end_w]
                    _, _, batch_tokens = batch_converter([("protein", sub_seq)])
                    batch_tokens = batch_tokens.to(device)

                    with torch.inference_mode():
                        results = model(batch_tokens, repr_layers=[repr_layer])
                        # Extraer tensores a CPU una sola vez
                        full_repr = results["representations"][repr_layer][0].cpu()
                        full_logits = results["logits"][0].cpu()

                    # 4. Asignar resultados a todas las mutaciones de esta ventana
                    for idx, mut_str, pos, pos_idx in mut_list:
                        # ESM embedding (+1 por el token <cls>)
                        df_chunk.at[idx, 'esm_embedding'] = full_repr[pos_idx + 1].numpy().astype(np.float16)

                        # ESM score
                        token_logits = full_logits[pos_idx + 1]
                        log_probs = torch.log_softmax(token_logits.float(), dim=-1)
                        try:
                            wt_token = alphabet.get_idx(mut_str[0])
                            mt_token = alphabet.get_idx(mut_str[-1])
                            df_chunk.at[idx, 'esm_score'] = (log_probs[mt_token] - log_probs[wt_token]).item()
                        except Exception:
                            df_chunk.at[idx, 'esm_score'] = 0.0

                        # Mapeo 3D (NaN = no valid structure for this residue; SenseBERT.forward
                        # imputes + flags it as input and masks it out of the reconstruction loss)
                        for col, val in residue_3d_values(struct_map, uses_interface, pos, mut_str[0]).items():
                            df_chunk.at[idx, col] = val
                        df_chunk.at[idx, 'structure_source'] = structure_source

                if torch.cuda.is_available(): torch.cuda.empty_cache()

            # 3D columns keep NaN = "no valid structure" (see above)
            df_chunk['esm_score'] = df_chunk['esm_score'].fillna(0.0)
            df_chunk.reset_index(drop=True).to_pickle(chunk_file)
            
    except KeyboardInterrupt:
        print("\n🛑 Embedding process interrupted by user. Consolidating calculated chunks...")

    all_chunks = []
    for f in sorted(temp_dir.glob("chunk_*.pkl"), key=lambda x: int(x.stem.split('_')[1])):
        all_chunks.append(pd.read_pickle(f))
    
    if not all_chunks: return
    df_final = pd.concat(all_chunks).reset_index(drop=True)
    if len(df_final) == 0: return

    for col in ['closeness_3d', 'betweenness_3d', 'salt_bridge_3d', 'is_interface_3d']:
        df_final[col] = pd.to_numeric(df_final[col], errors='coerce')  # object (None/NaN mix) -> float
    df_final['esm_score_raw'] = df_final['esm_score'].fillna(0.0)
    df_final['esm_score'] = df_final['esm_score'].fillna(0.0)

    scaler = StandardScaler()
    df_final['esm_score'] = scaler.fit_transform(df_final['esm_score'].values.reshape(-1, 1))

    # esm_embedding is stored at ESM's full dimensionality (no PCA): SenseBERT's
    # esm_projection MLP does the reduction itself, so predict.py/predict_full_protein.py
    # can feed raw ESM representations without needing any fitted transform from here.

    df_final.attrs["esm"] = esm_meta

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    df_final.to_pickle(output_file)
    for f in temp_dir.glob("*.pkl"): os.remove(f)
    temp_dir.rmdir()
    print(f"\nPROCESS COMPLETED! Enriched features saved at: {output_file}")

if __name__ == "__main__":

    LOG_FILE = "salida.log"

    parser = create_parser()
    args = parser.parse_args()
    
    if args.skip_collection:
        print(f"⏭️ --skip-collection: using the existing partitions in {args.dms_input}")
    else:
        print(f"=========================================================================")
        print(f" STARTING STAGE 1: Data Gathering into directory: {args.dms_input}")
        print(f"=========================================================================")

        try:
            run_data_collection(args.initial_protein, args.dms_input)
        except KeyboardInterrupt:
            print("\n⏭️ [STAGE 1 Interrupted] Saltando controladamente a la Etapa 2...")
    
    print("\n=========================================================================")
    print(" STARTING STAGE 2: ESM Language Model Embedding & Graph 3D Generation")
    print("\n=========================================================================")
    run_embeddings(args)