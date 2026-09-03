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
import esm
import numpy as np
import pandas as pd
import requests
import torch
import networkx as nx
from Bio.Blast import NCBIWWW, NCBIXML
from Bio.PDB import PDBParser
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


# =========================================================================
# PART 1: DATA COLLECTION FROM UNIPROT
# =========================================================================

def get_diverse_proteins_uniprot(limit=500):
    """
    Searches for a random keyword in UniProt to retrieve a diverse set of human protein IDs.
    Args:
        limit (int): Maximum number of protein IDs to retrieve (default: 500).
    Returns:
        list: A list of UniProt protein IDs.
    """
    keywords = ["kinase", "channel", "transporter", "structural", "enzyme", 
                "transcription", "collagen", "reproduction", "metabolism", "zinc"]
    
    random_kw = random.choice(keywords)
    search_url = f"https://rest.uniprot.org/uniprotkb/search?query={random_kw} AND taxonomy_id:9606&format=json&size={limit}"
    similar_ids = []
    try:
        res = requests.get(search_url)
        if res.status_code == 200:
            results = res.json().get('results', [])
            similar_ids = [e['primaryAccession'] for e in results]
    except Exception as e:
        print(f"⚠️ Error in diverse search: {e}")
    return similar_ids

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
        res = requests.get(url_info)
        if res.status_code != 200: return []
        data = res.json()
        interpro_ids = []
        for xref in data.get('uniProtKBCrossReferences', []):
            if xref.get('database') == 'InterPro':
                interpro_ids.append(xref.get('id'))
        if interpro_ids:
            ipr = interpro_ids[0]
            search_url = f"https://rest.uniprot.org/uniprotkb/search?query=xref:interpro:{ipr} AND taxonomy_id:9606&format=json&size={limit}"
            s_res = requests.get(search_url)
            if s_res.status_code == 200:
                similar_ids = [e['primaryAccession'] for e in s_res.json()['results']]
        if not similar_ids:
            prot_name = data.get('proteinDescription', {}).get('recommendedName', {}).get('fullName', {}).get('value', '')
            query_name = prot_name.split()[-1] if prot_name else "receptor"
            search_url = f"https://rest.uniprot.org/uniprotkb/search?query={query_name} AND taxonomy_id:9606&format=json&size={limit}"
            s_res = requests.get(search_url)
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
        response = requests.get(url, timeout=10)
    except Exception: return None
    
    domains, ptms, localizations = [], [], []
    if response.status_code == 200:
        data = response.json()
        features = data.get('features', [])
        for f in features:
            if f["location"]["start"] != f["location"]["end"]:
                if f['type'] in ["Extracellular", "Transmembrane", "Cytoplasmic", "Nuclear", "Mitochondrion", "Peroxisome", "Lysosome", "Golgi apparatus", "Endoplasmic reticulum"]:
                    localizations.append((f["type"], f["description"], f["location"]["start"]["value"], f["location"]["end"]["value"]))
                elif f['type'] == "Topological domain" and f["description"] in ["Extracellular", "Transmembrane", "Cytoplasmic", "Nuclear", "Mitochondrion", "Peroxisome", "Lysosome", "Golgi apparatus", "Endoplasmic reticulum"]:
                    localizations.append((f["description"], f["description"], f["location"]["start"]["value"], f["location"]["end"]["value"]))
                elif f['type'] == "Disulfide bond":
                    ptms.append((f["type"], f["description"], f["location"]["start"]["value"], f["location"]["end"]["value"]))
                else:
                    domains.append(f)
            elif f['type'] not in ["Natural variant", "Sequence conflict", "Alternative sequence", "Mutagenesis"]:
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

def download_variation_data(uniprot_id):
    """
    Downloads variation data for a given UniProt protein ID, including missense mutations and their effects.
    """
    url = f"https://www.ebi.ac.uk/proteins/api/variation/{uniprot_id}"
    headers = {"Accept": "application/json"}
    try:
        response = requests.get(url, headers=headers, timeout=10)
    except Exception: return None
    if response.status_code != 200: return None
    data = response.json()
    if "sequence" not in data: return None
    full_sequence = data["sequence"]
    structure_data = download_uniprot_features(uniprot_id)
    if not structure_data: structure_data = []
    variations = []
    for v in data.get("features", []):
        try:
            if v.get("consequenceType") == "missense":
                v_begin = int(v["begin"])
                nomenclature = f"{v.get('wildType', '?')}{v_begin}{v.get('mutatedType', '?')}"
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
                    r_start, r_end = int(row["Start"]), int(row["End"])
                    if row["General_type"] == "PTM" and row["Feature"] != "Disulfide bond":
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
                window_size = 20
                radius = window_size // 2
                pos = v_begin - 1
                start = max(0, pos - radius)
                end = min(len(full_sequence), pos + radius)
                fragment = full_sequence[start:end]
                left_pad = max(0, radius - pos)
                right_pad = window_size - (len(fragment) + left_pad)
                sequence_window = ("X" * left_pad) + fragment + ("X" * right_pad)
                variations.append({
                    "Protein_ID": uniprot_id, "Sequence_Window": sequence_window, "Nomenclature": nomenclature,
                    "Effect": effect, "Phenotypes": phenotypes, "Nearest_PTM": current_ptm,
                    "Distance_to_Nearest_PTM": distance_to_ptm, "Domain_Affected": current_domain, "Localization_Affected": current_loc,
                    "Residue_Position": v_begin  
                })
        except Exception: continue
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
            print(f"✅ Found {len(processed_ids)} proteins already stored. Omiting them.")

    cola_familia = [initial_protein]
    cola_similares, cola_diversa, all_rows = [], [], []
    MAX_PROTEINS = 100000

    with open(LOG_FILE, "w") as f_log:
        pbar = tqdm(total=MAX_PROTEINS, initial=min(len(processed_ids), MAX_PROTEINS), desc="Total Proteins Processed", unit="protein", file=f_log, mininterval=300.0) # Write every 5 minutes to avoid log file saturation

    try:
        while len(processed_ids) < MAX_PROTEINS:
            if cola_familia: uid = cola_familia.pop(0); tipo_busqueda = "FAMILY"
            elif cola_similares: uid = cola_similares.pop(0); tipo_busqueda = "SIMILAR"
            elif cola_diversa: uid = cola_diversa.pop(0); tipo_busqueda = "DIVERSE"
            else:
                cola_diversa.extend(get_diverse_proteins_uniprot(limit=500))
                if not cola_diversa: time.sleep(60); continue
                continue
            if uid in processed_ids: continue
            
            print(f"🚀 Processing [{tipo_busqueda}]: {uid}...")
            features = download_variation_data(uid)
            if features:
                valid_features = [f for f in features if f['Effect'] is not None]
                if valid_features:
                    all_rows.extend(valid_features)
                    processed_ids.add(uid)
                    pbar.update(1)
                    if len(cola_familia) < 100:
                        parientes = get_similar_proteins_uniprot(uid, limit=50)
                        cola_familia.extend([p for p in parientes if p not in processed_ids])
                else:
                    processed_ids.add(uid)
                    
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
        response = requests.get(api_url, timeout=10)
        if response.status_code != 200: return None
        
        data = response.json()
        structures = data.get(clean_uid, [])
        
        best_pdb_id = None
        receptor_chain = None
        
        for struct in structures:
            pdb_id = struct.get("pdb_id")
            summary_url = f"https://www.ebi.ac.uk/pdbe/api/pdb/entry/summary/{pdb_id}"
            sum_res = requests.get(summary_url, timeout=10)
            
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
        pdb_res = requests.get(pdb_download_url, timeout=15)
        if pdb_res.status_code == 200:
            return {
                "pdb_id": best_pdb_id,
                "pdb_string": pdb_res.text,
                "receptor_chain": receptor_chain
            }
            
    except Exception: return None
    return None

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
        ligand_coords = []
        
        target_receptor_chain = str(receptor_chain_id).strip().upper()
        
        for chain in model:
            chain_id = str(chain.id).strip().upper()
            for res in chain:
                if res.id[0] == " ":
                    ca_atom = None
                    for atom in res:
                        if str(atom.get_id()).strip().upper() == "CA":
                            ca_atom = atom
                            break
                    if ca_atom is not None:
                        if chain_id == target_receptor_chain:
                            receptor_residues.append(res)
                            receptor_coords.append(ca_atom.get_coord())
                        else:
                            ligand_coords.append(ca_atom.get_coord())
                            
        num_rec = len(receptor_coords)
        num_lig = len(ligand_coords)
        
        if num_rec == 0: return None
        if num_lig == 0: return None # If no ligand is present, the interface cannot be calculated

        G = nx.Graph()
        for i in range(num_rec): G.add_node(i, type="receptor")
        for i in range(num_lig): G.add_node(num_rec + i, type="ligand")
            
        all_coords = np.array(receptor_coords + ligand_coords)
        total_nodes = len(all_coords)
        
        threshold_intra = 7.5  
        threshold_inter = 8.0  
        is_interface = np.zeros(num_rec)
        
        for i in range(total_nodes):
            for j in range(i + 1, total_nodes):
                dist = np.linalg.norm(all_coords[i] - all_coords[j])
                if i < num_rec and j < num_rec:
                    if dist <= threshold_intra: G.add_edge(i, j, weight=1.0 / (dist + 1e-5))
                elif (i < num_rec and j >= num_rec) or (i >= num_rec and j < num_rec):
                    if dist <= threshold_inter:
                        G.add_edge(i, j, weight=1.0)
                        rec_idx = i if i < num_rec else j
                        is_interface[rec_idx] = 1
                else:
                    if dist <= threshold_intra: G.add_edge(i, j, weight=1.0 / (dist + 1e-5))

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
                "resname_3d": str(r.get_resname()).strip().upper()
            }
        return struct_features
    except Exception: return None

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
    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{clean_uid}"
    pdb_string = None
    
    try:
        api_res = requests.get(api_url, timeout=10)
        if api_res.status_code == 200:
            data = api_res.json()
            if data and len(data) > 0:
                pdb_url = data[0].get("pdbUrl")
                pdb_res = requests.get(pdb_url, timeout=10)
                if pdb_res.status_code == 200: pdb_string = pdb_res.text
        if not pdb_string:
            fallback_url = f"https://alphafold.ebi.ac.uk/files/AF-{clean_uid}-F1-model_v4.pdb"
            fallback_res = requests.get(fallback_url, timeout=10)
            if fallback_res.status_code == 200: pdb_string = fallback_res.text
    except Exception: return None

    if not pdb_string: return None

    try:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(clean_uid, io.StringIO(pdb_string))
        residues, ca_coords = [], []
        
        for model in structure:
            for chain in model:
                for res in chain:
                    if res.id[0] == " ":
                        ca_atom = None
                        for atom in res:
                            if str(atom.get_id()).strip().upper() == "CA":
                                ca_atom = atom
                                break
                        if ca_atom is not None:
                            residues.append(res)
                            ca_coords.append(ca_atom.get_coord())
                            
        if not residues or len(residues) < 2: return None
        ca_coords = np.array(ca_coords)
        num_residues = len(residues)
        
        G = nx.Graph()
        for i in range(num_residues): G.add_node(i)
        
        threshold = 7.5
        edges_added = 0
        for i in range(num_residues):
            for j in range(i + 1, num_residues):
                dist = np.linalg.norm(ca_coords[i] - ca_coords[j])
                if dist <= threshold:
                    G.add_edge(i, j, weight=1.0 / (dist + 1e-5))
                    edges_added += 1
                    
        if edges_added == 0:
            for i in range(num_residues - 1): G.add_edge(i, i + 1, weight=1.0)
                    
        closeness = nx.closeness_centrality(G)
        k_sample = min(50, num_residues)
        betweenness = nx.betweenness_centrality(G, k=k_sample, seed=42)
        
        acidic, basic = {"ASP", "GLU"}, {"ARG", "LYS", "HIS"}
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
                                if np.linalg.norm(at_i.get_coord() - at_j.get_coord()) <= 4.0:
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
                "resname_3d": str(r.get_resname()).strip().upper()
            }
        return struct_features
    except Exception: return None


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
        res = requests.get(url, timeout=10)
        if res.status_code == 200: return res.json().get('sequence', {}).get('value', None)
    except Exception: return None
    return None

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

    if args.dms_input.is_dir():
        print(f"📂 Partition directory detected: {args.dms_input}")
        pkl_files = glob.glob(os.path.join(args.dms_input, "*.pkl"))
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
            if not df_processed.empty:
                print(f"✅ Found {len(df_processed)} already processed entries. Cleaning duplicates and aligning...")
                df_full = df_full.drop_duplicates(subset=['Protein_ID', args.mutation_col])
                df_processed = df_processed.drop_duplicates(subset=['Protein_ID', args.mutation_col])
                
                df_full = df_full.set_index(['Protein_ID', args.mutation_col])
                df_processed = df_processed.set_index(['Protein_ID', args.mutation_col])
                df_full.update(df_processed[['esm_embedding', 'esm_score', 'closeness_3d', 'betweenness_3d', 'salt_bridge_3d']])
                df_full = df_full.reset_index()
                print(" -> 🔄 Dataset actualizado con éxito con el progreso recuperado.")
                del df_processed
                df_existing = None
        except Exception as e:
            print(f"⚠️ Could not merge existing output: {e}. Running fresh pipeline.")

    chunk_size = 1000
    print(f"📊 Consolidated total dataset: {total_rows} rows. Processing blocks...")
    temp_dir = pathlib.Path("temp_esm_chunks")
    temp_dir.mkdir(exist_ok=True)

    d_3to1 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLU':'E','GLN':'Q','GLY':'G','HIS':'H',
              'ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W',
              'TYR':'Y','VAL':'V'}

    try:
        for i in range(0, total_rows, chunk_size):
            chunk_file = temp_dir / f"chunk_{i}.pkl"
            if chunk_file.exists(): continue

            df_chunk = df_full.iloc[i : i + chunk_size].copy()
            for col in ['esm_embedding', 'esm_score', 'closeness_3d', 'betweenness_3d', 'salt_bridge_3d']:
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
                
                complex_data = get_best_complex_pdb_by_uniprot(prot_id)
                struct_map = (
                    extract_3d_protein_protein_interface(
                        prot_id, complex_data['pdb_string'], complex_data['receptor_chain']
                    ) if complex_data else None
                )
                usa_interfaz = True
                
                sub_indices = df_chunk[df_chunk['Protein_ID'] == prot_id].index
                if len(sub_indices) == 0:
                    continue

                # 1. Validación de tasa de coincidencia estructural
                coincidencias = 0
                valid_muts = []
                for idx in sub_indices:
                    m_str = str(df_chunk.at[idx, args.mutation_col]).strip()
                    num_match = re.search(r'\d+', m_str)
                    if not num_match:
                        continue
                    
                    pos = int(num_match.group()) - args.offset_idx
                    valid_muts.append((idx, m_str, pos))
                    if struct_map and pos in struct_map:
                        if d_3to1.get(struct_map[pos].get("resname_3d", ""), "X") == m_str[0]:
                            coincidencias += 1
                
                tasa = (coincidencias / len(sub_indices)) if len(sub_indices) > 0 else 0
                if tasa < 0.80:
                    struct_map = extract_3d_structural_features(prot_id)
                    usa_interfaz = False

                # 2. Agrupación por ventanas para proteínas largas (o ventana única si <= 1022)
                # Estructura de ventanas: (start_w, end_w) -> lista de (idx, mut_str, pos_idx_relativo)
                windows = {}
                seq_len = len(full_seq)

                for idx, mut_str, pos in valid_muts:
                    if seq_len <= 1022:
                        start_w, end_w = 0, seq_len
                        pos_idx = pos - 1
                    else:
                        start_w = max(0, pos - 511)
                        end_w = min(seq_len, start_w + 1022)
                        if end_w - start_w < 1022:
                            start_w = max(0, end_w - 1022)
                        pos_idx = (pos - start_w) - 1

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
                        results = model(batch_tokens, repr_layers=[33])
                        # Extraer tensores a CPU una sola vez
                        full_repr = results["representations"][33][0].cpu()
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

                        # Mapeo 3D
                        if struct_map and pos in struct_map and d_3to1.get(struct_map[pos].get("resname_3d", ""), "X") == mut_str[0]:
                            df_chunk.at[idx, 'closeness_3d'] = struct_map[pos]['closeness_3d']
                            df_chunk.at[idx, 'betweenness_3d'] = struct_map[pos]['betweenness_3d']
                            df_chunk.at[idx, 'salt_bridge_3d'] = struct_map[pos]['is_interface'] if usa_interfaz else struct_map[pos]['salt_bridge_3d']
                            df_chunk.at[idx, 'is_interface_3d'] = struct_map[pos]['is_interface'] if usa_interfaz else 0
                        else:
                            df_chunk.at[idx, 'closeness_3d'] = 0.0
                            df_chunk.at[idx, 'betweenness_3d'] = 0.0
                            df_chunk.at[idx, 'salt_bridge_3d'] = 0
                            df_chunk.at[idx, 'is_interface_3d'] = 0

                if torch.cuda.is_available(): torch.cuda.empty_cache()

            df_chunk['closeness_3d'] = df_chunk['closeness_3d'].fillna(0.0)
            df_chunk['betweenness_3d'] = df_chunk['betweenness_3d'].fillna(0.0)
            df_chunk['salt_bridge_3d'] = df_chunk['salt_bridge_3d'].fillna(0)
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

    df_final['esm_score_raw'] = df_final['esm_score'].fillna(0.0)
    df_final['esm_score'] = df_final['esm_score'].fillna(0.0)
    
    scaler = StandardScaler()
    df_final['esm_score'] = scaler.fit_transform(df_final['esm_score'].values.reshape(-1, 1))

    try:
        esm_matrices = np.stack(df_final['esm_embedding'].dropna().values)
        pca = PCA(n_components=64, random_state=42) 
        esm_reduced = pca.fit_transform(esm_matrices)
        
        valid_idx = df_final[df_final['esm_embedding'].notna()].index
        for idx, vec in zip(valid_idx, esm_reduced):
            df_final.at[idx, 'esm_embedding'] = vec.astype(np.float16)
    except Exception: pass

    df_final.to_pickle(output_file)
    for f in temp_dir.glob("*.pkl"): os.remove(f)
    temp_dir.rmdir()
    print(f"\nPROCESS COMPLETED! Enriched features saved at: {output_file}")

if __name__ == "__main__":

    LOG_FILE = "salida.log"

    parser = create_parser()
    args = parser.parse_args()
    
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