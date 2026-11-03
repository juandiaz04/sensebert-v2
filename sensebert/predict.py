import argparse
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from sensebert import http_cache
import torch
import esm
from scipy.spatial.distance import mahalanobis # Criterion to consider your variant as more pathogenic than X%
from torch import nn
import contextlib


from sensebert.model import SenseBERT, free_objective_of
from sensebert.utils import assign_keyword, evaluate_model, MutationEffectDataset, compute_esm_score_stats, vocab_mapping, categorical_vocab_size
from sensebert.create_dataset import choose_structure, load_structure, download_uniprot_features, esm_residue_outputs
from sensebert.protein_graph import residue_3d_values, build_protein_graph, sequence_window
from sensebert.foldx_features import structure_source_of
from sensebert.ptm_graph_features import get_protein_ptm_graph_features
from sensebert.constants import (
    AA_TO_IDX, VOCAB_DOMAIN, VOCAB_PTM, VOCAB_LOCALIZATION, aa3_to_1,
    LOCALIZATION_FEATURE_TYPES, PTM_EXCLUDED_FEATURE_TYPES, DISULFIDE_BOND_TYPE,
)

PTM_GRAPH_UNKNOWN = (float("nan"),) * 3  # dist_min, count_in_radius, density -- unknown (no valid structure)


def decide_structure(protein_id, reference_df, mutations):
    """Structure for the protein's 3D / PTM-graph features, with the training criterion:
    if the protein is in the training corpus, the structure_source stored there (so the
    features are computed exactly as in training); otherwise create_dataset.choose_structure
    over `mutations` (nomenclature strings; only WT letter + position are used).
    Returns (struct_map, uses_interface, structure_source)."""
    if reference_df is not None and "structure_source" in reference_df.columns:
        rows = reference_df[reference_df["Protein_ID"] == protein_id]
        if len(rows) > 0:
            source = structure_source_of(rows)
            struct_map, uses_interface = load_structure(protein_id, source)
            return struct_map, uses_interface, source
    return choose_structure(protein_id, mutations)

def create_parser():
    parser = argparse.ArgumentParser(description="Inference script for SenseBERT tailored to exact EVE ASM column structures.")
    parser.add_argument('-p', '--protein', type=str, required=True, help="UniProt Protein Accession (e.g., P23945) OR Entry Name (e.g., FSHR_HUMAN)")
    parser.add_argument('-m', '--mutation', type=str, required=True, help="Mutation in nomenclature format (e.g., D567N)")
    parser.add_argument('--esm_model', type=str, required=True, help="Path to local ESM model .pt file")
    parser.add_argument('--weights', type=str, required=True, help="Path to SenseBERT best_model.pth weights")
    parser.add_argument('--scores_db', type=str, required=True, help="Path to the saved CSV/PKL containing all training database scores for percentile extraction")
    parser.add_argument('--reference_pickle', type=str, required=True, help="Path to the full corpus PKL produced by create_dataset.py (must contain 'esm_score_raw'), used to reproduce the StandardScaler that was applied to esm_score at training time. esm_score is not fed to the model itself (see model.py) but is still reported/used for diagnostics -- this keeps it on the same scale as the training dataframe")

    parser.add_argument('--eve_db', type=str, default=None, help="Path to the directory containing individual EVE score CSV files (if omitted, no EVE score is looked up)")
    parser.add_argument('--ptm_graph_radius', type=int, default=5, help="Hop-count radius for the ptm_graph_count_radius feature (default: 5)")
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'], default='cpu')
    return parser

def silent_evaluate(*args, **kwargs):
    """
    Decorator used to silently run SenseBERT prediction function
    """
    with open(os.devnull, "w") as fnull:
        with contextlib.redirect_stdout(fnull):
            return evaluate_model(*args, **kwargs)

def fetch_uniprot_data(protein_input):
    """
    Fetches full sequence, technical features, and standardized entry name
    Supports both UniProt Accession IDs (P23945) and Entry Names (FSHR_HUMAN).
    Args:
    protein_input (str, required=True): UniProt Accession ID or Entry Name
    Returns:
    sequence: Full amino acid sequence
    features: Dictionary containing functional data (domains, variants, etc.)
    protein_name: Standardized protein entry name (FSHR_HUMAN)
    """
    is_entry_name = "_" in protein_input
    
    # Manages API request depending on the input
    if is_entry_name:
        url = f"https://rest.uniprot.org/uniprotkb/search?query=id:{protein_input}&format=json&size=1"
    else:
        url = f"https://rest.uniprot.org/uniprotkb/{protein_input}.json"
        
    # Raises error if string is not valid or data does not exist in UniProt
    res = http_cache.get(url)
    if res.status_code != 200:
        print(f"Error fetching UniProt data for input: {protein_input}")
        sys.exit(1)
        
    data = res.json()
    
    if is_entry_name:
        results = data.get('results', [])
        if not results:
            print(f"❌ No UniProt entry found matching the name: {protein_input}")
            sys.exit(1)
        data = results[0]

    sequence = data.get('sequence', {}).get('value', None)
    features = data.get('features', [])
    protein_name = data.get('uniProtkbId', None)
    return sequence, features, protein_name

def extract_structural_features(features, v_begin):
    """Processes UniProt features to isolate the specific context of the mutation position.
    Args:
    features: Dictionary containing functional data (domains, variants, etc.)
    v_begin: Mutated position in the aa chain
    Returns:
    current_ptm: Closest PTM from the mutation site
    distance_to_ptm: Distance from mutation site to current_ptm
    current_domain: Functional domain in which mutation site is located
    current_loc: Subcellular localization of the mutation site
    """
    localizations, ptms, domains = [], [], []
    
    for f in features:
        if "location" not in f or "start" not in f["location"]: continue
        try:
            start = int(f["location"]["start"]["value"])
            end = int(f["location"]["end"]["value"])
        except (ValueError, KeyError):
            continue

        if start != end:
            if f['type'] in LOCALIZATION_FEATURE_TYPES:
                localizations.append((f["type"], f.get("description", ""), start, end))
            elif f['type'] == "Topological domain" and f.get("description", "") in LOCALIZATION_FEATURE_TYPES:
                localizations.append((f["description"], f["description"], start, end))
            elif f['type'] == DISULFIDE_BOND_TYPE:
                ptms.append((f["type"], f.get("description", ""), start, end))
            else:
                domains.append(f)
        elif f['type'] not in PTM_EXCLUDED_FEATURE_TYPES:
            ptms.append((f["type"], f.get("description", ""), start, end))

    distance_to_ptm = float('inf')
    current_ptm, current_domain, current_loc = None, None, None

    for loc_type, desc, start, end in localizations:
        if start <= v_begin <= end: current_loc = f"{loc_type}: {desc}"
    for f in domains:
        if int(f["location"]["start"]["value"]) <= v_begin <= int(f["location"]["end"]["value"]):
            current_domain = f"{f['type']}: {f.get('description', '')}"
    for ptm_type, desc, start, end in ptms:
        if ptm_type != "Disulfide bond":
            if start <= v_begin <= end:
                distance_to_ptm = 0
                current_ptm = f"{ptm_type}: {desc}"
            else:
                new_dist = min(abs(v_begin - start), abs(v_begin - end))
                if new_dist < distance_to_ptm:
                    distance_to_ptm = new_dist
                    current_ptm = f"{ptm_type}: {desc}"

    return current_ptm, distance_to_ptm, current_domain, current_loc


def main():
    parser = create_parser()
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    # Parsing Mutation Info. Mutation must be in the standard format A123B
    try:
        wt_aa = args.mutation[0]
        mut_aa = args.mutation[-1]
        v_begin = int(args.mutation[1:-1])
    except Exception:
        print("❌ Error parsing nomenclature. Use standard format like 'D567N'.")
        sys.exit(1)

    print(f"🧬 Extracting annotations for input token '{args.protein}' - {args.mutation}...")
    full_seq, features, protein_name = fetch_uniprot_data(args.protein)
    
    if not full_seq or v_begin > len(full_seq):
        print("❌ Invalid mutation index for the retrieved protein sequence.")
        sys.exit(1)

    # Extract Structural Context from UniProt
    current_ptm, distance_to_ptm, current_domain, current_loc = extract_structural_features(features, v_begin)

    # Training corpus: needed for the structure decision and the esm_score standardization
    print(f"Loading reference corpus: {args.reference_pickle}...")
    reference_df = pd.read_pickle(args.reference_pickle) if args.reference_pickle.endswith(('.pkl', '.pkl.gz')) else pd.read_csv(args.reference_pickle)

    # Extract 3D graph structural features (closeness/betweenness/salt-bridge centrality)
    # from the same structure training used (create_dataset.choose_structure)
    print("Extracting 3D graph structural features...")
    struct_map_3d, uses_interface, structure_source = decide_structure(args.protein, reference_df, [args.mutation])
    print(f"Structure: {structure_source}")
    vals_3d = residue_3d_values(struct_map_3d, uses_interface, v_begin, wt_aa)
    closeness_val = vals_3d["closeness_3d"]
    betweenness_val = vals_3d["betweenness_3d"]
    salt_val = vals_3d["salt_bridge_3d"]
    interface_val = vals_3d["is_interface_3d"]

    # Extract graph-based PTM proximity features (hop-distance to every PTM on the protein)
    print("Extracting graph-based PTM proximity features...")
    with tempfile.TemporaryDirectory(prefix="ptm_graph_") as ptm_work_dir:
        ptm_graph_map = get_protein_ptm_graph_features(args.protein, Path(ptm_work_dir), radius=args.ptm_graph_radius,
                                                       structure_source=structure_source)
    # None = no valid structure; a residue absent from the map is not modeled -> unknown too.
    # A protein without PTMs comes back with (inf, 0, 0), i.e. a known "no PTM".
    ptm_graph_vals = (ptm_graph_map or {}).get(v_begin, PTM_GRAPH_UNKNOWN)

    # Creating DataFrame
    single_entry = {
        "Protein_ID": args.protein,
        "Nomenclature": args.mutation,
        "Nearest_PTM": current_ptm if current_ptm else "Unknown",
        "Distance_to_Nearest_PTM": distance_to_ptm,  # inf = protein without PTM sites (flagged in SenseBERT)
        "Domain_Affected": current_domain if current_domain else "Unknown",
        "Localization_Affected": current_loc if current_loc else "Unknown"
    }
    df_infer = pd.DataFrame([single_entry])

    # Run ESM-1v for Representation and Score Extraction
    print("Running ESM Model...")
    model_esm, alphabet = esm.pretrained.load_model_and_alphabet(args.esm_model)
    model_esm.eval().to(device)
    
    # Last ESM layer, on the same window as create_dataset.py (centred on the mutation
    # for proteins longer than ESM's 1022-residue limit)
    repr_layer = model_esm.num_layers
    esm_out = esm_residue_outputs(model_esm, alphabet, full_seq, [v_begin], repr_layer, device)

    if v_begin in esm_out:
        residue_repr, token_logits = esm_out[v_begin]
        embedding = residue_repr.numpy().astype(np.float16)
        log_probs = torch.log_softmax(token_logits.float(), dim=-1)
        wt_idx = alphabet.get_idx(wt_aa)
        mt_idx = alphabet.get_idx(mut_aa)
        esm_score = (log_probs[mt_idx] - log_probs[wt_idx]).item()
    else:
        embedding = np.zeros(model_esm.embed_dim, dtype=np.float16)
        esm_score = 0.0

    df_infer['esm_embedding'] = [embedding]
    df_infer['esm_score_raw'] = esm_score

    # Standardize esm_score the SAME way create_dataset.py did before training (raw
    # log-likelihood-ratio -> z-score). That StandardScaler is never persisted, so we
    # reproduce its mean/std from the original corpus pickle. esm_score is not fed to
    # the model (see model.py) but is kept on a training-matched scale for diagnostics
    # (see utils.compute_esm_score_stats).
    print("Standardizing esm_score using the reference corpus...")
    esm_mean, esm_std = compute_esm_score_stats(reference_df)
    df_infer['esm_score'] = (esm_score - esm_mean) / esm_std

    # Vocabulary Mapping (Concept Categorization)
    df_infer["Domain_Affected"] = assign_keyword(df_infer, VOCAB_DOMAIN, "Domain_Affected", args.device)
    df_infer["Nearest_PTM"] = assign_keyword(df_infer, VOCAB_PTM, "Nearest_PTM", args.device)
    df_infer["Localization_Affected"] = assign_keyword(df_infer, VOCAB_LOCALIZATION, "Localization_Affected", args.device)


    # Model geometry is read from the checkpoint itself. train.py saves a dict
    # {'state_dict': ..., 'esm_dim': ..., mappings}; plain state_dicts are accepted too.
    print("Inspecting SenseBERT checkpoint...")
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    target_dim = state_dict["esm_projection.0.weight"].shape[1]
    target_vocab_size = state_dict["global_tokenizer.weight"].shape[0]
    print(f"Entry vector expected with dim = {target_dim}")
    print(f"Vocabulary expected with dim = {target_vocab_size}")

    # The model consumes raw ESM representations (no PCA). A mismatch means the
    # checkpoint was trained on a different ESM model, or on the old PCA-reduced
    # embeddings -- there is no valid way to adapt the vector, so stop here.
    if len(embedding) != target_dim:
        print(f"❌ ESM model gives {len(embedding)}-dim embeddings but the checkpoint expects {target_dim}. "
              "Use the same ESM model as in training, or retrain the checkpoint (checkpoints from "
              "before the PCA removal expect PCA-reduced embeddings and cannot be used).")
        sys.exit(1)

    # Categorical indices are fixed by constants.py, so the checkpoint's tokenizer must
    # match them exactly; older checkpoints used data-dependent indices.
    if target_vocab_size != categorical_vocab_size():
        print(f"❌ Checkpoint vocabulary size {target_vocab_size} != {categorical_vocab_size()} expected from "
              "constants.py. The checkpoint was trained with other categorical indices; retrain it.")
        sys.exit(1)

    # Residue graph, only if the checkpoint was trained with it: built on the fly for this
    # protein, on the same structure as the 3D features above (protein_graph.py)
    uses_graph = any(k.startswith("graph_encoder.") for k in state_dict)
    graph_kwargs = {}
    if uses_graph:
        print("Building residue graph...")
        residue_graph = build_protein_graph(
            full_seq, download_uniprot_features(args.protein), struct_map_3d, uses_interface, structure_source
        )
        graph_kwargs = dict(graph_store={args.protein: residue_graph},
                            protein_ids=[args.protein, args.protein], residue_positions=[v_begin, v_begin])

    # Dataset creation
    print("Building DataLoader based on class MutationEffectDataset...")

    wt_aa_idx = AA_TO_IDX.get(wt_aa, 20)
    mut_aa_idx = AA_TO_IDX.get(mut_aa, 20)

    # Sequence window around the mutation site (same definition as training)
    sequence_window_idxs = [AA_TO_IDX.get(aa, 20) for aa in sequence_window(full_seq, v_begin)]

    # Mapping contextual features to their vocabularies, with the same fixed
    # constants.py-based indices used in training (utils.vocab_mapping)
    domain_mapping = vocab_mapping(VOCAB_DOMAIN)
    ptm_mapping = vocab_mapping(VOCAB_PTM)
    loc_mapping = vocab_mapping(VOCAB_LOCALIZATION)

    domain_idx = domain_mapping.get(df_infer['Domain_Affected'].iloc[0], 0)
    ptm_idx = ptm_mapping.get(df_infer['Nearest_PTM'].iloc[0], 0)
    loc_idx = loc_mapping.get(df_infer['Localization_Affected'].iloc[0], 0)

    # Dataset instantiation
    inference_dataset = MutationEffectDataset(
        esm_reprs=[df_infer['esm_embedding'].iloc[0], df_infer['esm_embedding'].iloc[0]],
        esm_scores=[df_infer['esm_score'].iloc[0], df_infer['esm_score'].iloc[0]],
        ptm_type_labels=[ptm_idx, ptm_idx],
        domain_labels=[domain_idx, domain_idx],
        loc_labels=[loc_idx, loc_idx],
        effect_labels=[0.0, 0.0],  
        distance_to_ptm=[df_infer['Distance_to_Nearest_PTM'].iloc[0], df_infer['Distance_to_Nearest_PTM'].iloc[0]],
        wt_amino_acid=[wt_aa_idx, wt_aa_idx],
        mut_amino_acid=[mut_aa_idx, mut_aa_idx],
        num_loc=len(loc_mapping) - 1,
        num_dom=len(domain_mapping) - 1,
        phenotype_labels=[0, 0],
        raw_esm_scores=[df_infer['esm_score_raw'].iloc[0], df_infer['esm_score_raw'].iloc[0]],
        sequence_windows=[sequence_window_idxs, sequence_window_idxs],
        closeness=[closeness_val, closeness_val],
        betweenness=[betweenness_val, betweenness_val],
        salt_bridge=[salt_val, salt_val],
        is_interface=[interface_val, interface_val],
        ptm_graph_features=[list(ptm_graph_vals), list(ptm_graph_vals)],
        **graph_kwargs,
    )

    single_loader = torch.utils.data.DataLoader(inference_dataset, batch_size=2, shuffle=False)

    # Model inicialization and inference
    print("Loading SenseBERT with training weights")
    sense_model = SenseBERT(esm_dim=target_dim, total_vocab_size=target_vocab_size, use_graph=uses_graph,
                            free_objective=free_objective_of(state_dict))
    sense_model.load_state_dict(state_dict)
    sense_model.eval().to(device)
    print("Model ready for inference")

    print("Starting inference...")
    criterion_dummy = nn.BCEWithLogitsLoss()
    
    _, _, _, tot_probs, _ = silent_evaluate(sense_model, single_loader, criterion_dummy, device)
    probability = float(tot_probs[0])

    eve_score_found = None
    
    if protein_name is not None and args.eve_db is not None:
        expected_csv_path = os.path.join(args.eve_db, f"{protein_name}.csv")
        print(f"Searching evolution map file (EVE scores): {expected_csv_path}...")
        
        if os.path.exists(expected_csv_path):
            try:
                # Carga del CSV individual de EVE
                df_protein_eve = pd.read_csv(expected_csv_path, low_memory=False)
                
                # Buscamos la mutación haciendo coincidir de forma estricta sus tres propiedades segregadas
                match_row = df_protein_eve[
                    (df_protein_eve['wt_aa'] == wt_aa) & 
                    (df_protein_eve['position'].astype(int) == v_begin) & 
                    (df_protein_eve['mt_aa'] == mut_aa)
                ]
                
                if not match_row.empty:
                    # Extraemos el valor real desde la columna 'EVE_scores_ASM' tal como indicaste
                    eve_score_found = float(match_row['EVE_scores_ASM'].iloc[0])
                    print(f"Mutation found in EVE database with score = {eve_score_found:.4f}")
                else:
                    print(f"File '{protein_name}.csv' exists, but does not contain the variant '{args.mutation}'.")
            except Exception as e:
                print(f"Exception reading CSV EVE file {e}")
        else:
            print(f"File '{protein_name}.csv' not found")
    else:
        print(f"Protein entry name is not valid")

    # Load Database scores for statistics
    db_scores = pd.read_pickle(args.scores_db) if args.scores_db.endswith('.pkl') else pd.read_csv(args.scores_db) # to compare with other SenseBERT scores
    
    print("\n" + "="*50)
    print("                  INFERENCE RESULTS                     ")
    print("="*50)
    print(f"Mutation Analyzed: {protein_name if protein_name else args.protein} - {args.mutation}")
    print(f"SenseBERT Pathogenicity Probability Score: {probability:.4f}")

    # Inference: Double if EVE score is available, single otherwise
    if eve_score_found is None:
        all_sb_probs = db_scores['SenseBERT_prob'].values 
        percentile = (all_sb_probs < probability).mean() * 100
        
        print(f"Mode: Single Inference (SenseBERT Only - No EVE Reference Mapping)")
        print(f"This mutation is more pathogenic than {percentile:.2f}% of the mutations in the training database.")
    
    else:
        print(f"Mode: Dual Inference Enabled (SenseBERT + MSAs via Direct EVE File)")
        print(f"EVE Score: {eve_score_found:.4f}")
        
        # Benign point filter to calculate Mahalanobis distance
        df_benign_global = db_scores[db_scores['Real_Label'] == 0][['EVE_scores', 'SenseBERT_prob']].dropna()
        
        if len(df_benign_global) > 2:
            centroid_benign = df_benign_global.mean().values
            covariance_matrix = df_benign_global.cov().values
            inv_covariance = np.linalg.inv(covariance_matrix)
            
            mutation_point = np.array([eve_score_found, probability])
            d_mahalanobis = mahalanobis(mutation_point, centroid_benign, inv_covariance)
            
            print(f"Calculated Mahalanobis distance to global benign cluster: {d_mahalanobis:.4f}")
            
            all_distances = []
            for idx, row in df_benign_global.iterrows():
                all_distances.append(mahalanobis(row.values, centroid_benign, inv_covariance))
                
            distance_percentile = (np.array(all_distances) < d_mahalanobis).mean() * 100
            
            # Distance of the mutation to benign centroid
            print(f"According to the bidimensional representation, this mutation is more pathogenic than {distance_percentile:.2f}% of benign mutations")
        else:
            print("Insufficient global benign mutations found in the scores database to compute covariance.")

if __name__ == "__main__":
    main()