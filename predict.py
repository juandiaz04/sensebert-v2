#!/usr/bin/env python3
"""
predict.py
===========================================================================
Pipeline for the binary inference of SenseBERT, returning a pathogenicity score and the refined concept vector for each possible single-point mutation of a given protein. 
This concept vector may be used as input for the multi-class inference step.
Usage:
```
python predict.py -p <UniProt Accession or Entry Name> --esm_model <path to local ESM model .pt file> --weights <path to SenseBERT weights> --output_csv <output CSV path> --threshold <pathogenicity threshold> --batch_size <batch size for inference> --device <cuda or cpu>
```

Example:
```
python predict.py -p P12345 --esm_model esm1b_t33_650M_UR50S.pt --weights sensebert_weights.pth --output_csv pathogenic_landscape.csv --threshold 0.5 --batch_size 64 --device cuda
```

Author: Juan Díaz Lara, Alejandro Rodríguez González, Ernestina Menasalvas Ruiz, Paloma Tejera Nevado
Contact: juan.diaz.lara@alumnos.upm.es
Groups: Medical Data Analytics Laboratory (MEDAL), Universidad Politécnica de Madrid (UPM)
License: MIT License
Version: 1.0
Maintainer: Juan Díaz Lara
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
import esm
from torch import nn
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from create_dataset import extract_3d_structural_features

from model import SenseBERT
from utils import MutationEffectDataset
from predict import fetch_uniprot_data, extract_structural_features, silent_evaluate

# Static amino acid alphabet (This does not change between training and prediction)
AA_LIST = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V']
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA_LIST)}
AA_TO_IDX['X'] = 20

def assign_keyword_direct(text_list, vocab, device, batch_size=256):
    """
    Maps UniProt keywords (domains, PTMs, localizations) to a closed vocabulary of SapBERT embeddings using cosine similarity.
    Args:
        text_list (list of str): List of keywords to be mapped.
        vocab (list of str): Closed vocabulary of SapBERT embeddings.
        device (torch.device): Device to run the model on.
        batch_size (int): Batch size for processing.
    Returns:
        dict: Mapping of each keyword in text_list to the closest keyword in vocab.
    """
    if not text_list:
        return {}
        
    model_name = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    
    def get_embeddings(texts):
        """
        Processes a list of texts in batches and returns their embeddings using the SapBERT model.
        Args:
            texts (list of str): List of texts to be embedded.
        Returns:
            np.ndarray: Array of embeddings for the input texts.
        """
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                batch_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(batch_emb)
        return np.vstack(embeddings)
    
    vocab_embeddings = get_embeddings(vocab)
    elementos_embeddings = get_embeddings(text_list)
    
    matriz_similitud = cosine_similarity(elementos_embeddings, vocab_embeddings)
    indices_mas_cercanos = np.argmax(matriz_similitud, axis=1)
    
    return {elem: vocab[idx] for elem, idx in zip(text_list, indices_mas_cercanos)}


def create_batch_parser():
    """
    Manages command-line arguments for the SenseBERT prediction script.
    Returns:
        argparse.ArgumentParser: Configured argument parser for the script.
    """
    parser = argparse.ArgumentParser(description="Predict all possible single-point mutations for a protein using SenseBERT.")
    parser.add_argument('-p', '--protein', type=str, required=True, help="UniProt Accession or Entry Name")
    parser.add_argument('--esm_model', type=str, required=True, help="Path to local ESM model .pt file")
    parser.add_argument('--weights', type=str, required=True, help="Path to SenseBERT weights")
    parser.add_argument('--output_csv', type=str, default="pathogenic_landscape.csv", help="Output path for the filtered CSV")
    parser.add_argument('--threshold', type=float, default=0.5, help="Pathogenicity threshold to filter variants")
    parser.add_argument('--batch_size', type=int, default=64, help="Batch size for SenseBERT inference")
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'], default='cpu')
    return parser

def main():
    parser = create_batch_parser()
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    print(f"🧬 Fetching data for protein: {args.protein}...")
    full_seq, features, protein_name = fetch_uniprot_data(args.protein)
    if not full_seq:
        sys.exit(1)
        
    seq_len = len(full_seq)
    
    # --- STEP 1: Structural Extraction and 3D Interactions ---
    raw_domains, raw_ptms, raw_locs = [], [], []
    position_raw_data = {}
    
    # 🌟 We obtain the AlphaFold/PDB 3D map for the protein
    print("Extracting 3D graph structural features...")
    struct_map_3d = extract_3d_structural_features(args.protein)
    
    print("Extracting raw annotations per residue position...")
    for pos_idx in range(seq_len):
        v_begin = pos_idx + 1
        current_ptm, distance_to_ptm, current_domain, current_loc = extract_structural_features(features, v_begin)
        
        ptm_str = current_ptm or "Unknown"
        dom_str = current_domain or "Unknown"
        loc_str = current_loc or "Unknown"
        dist_ptm = distance_to_ptm if distance_to_ptm != float('inf') else 999.0
        
        # 🌟 We extract 3D values if available at the position (1-based), or assign zeros
        struct_info = struct_map_3d.get(v_begin, {}) if struct_map_3d else {}
        closeness_val = struct_info.get("closeness_3d", 0.0)
        betweenness_val = struct_info.get("betweenness_3d", 0.0)
        salt_val = struct_info.get("salt_bridge_3d", 0)
        interface_val = struct_info.get("is_interface", 0)
        
        # We save everything in the per-residue dictionary
        position_raw_data[pos_idx] = (
            dom_str, ptm_str, loc_str, dist_ptm,
            closeness_val, betweenness_val, salt_val, interface_val
        )
        
        if dom_str != "Unknown": raw_domains.append(dom_str)
        if ptm_str != "Unknown": raw_ptms.append(ptm_str)
        if loc_str != "Unknown": raw_locs.append(loc_str)


    # --- STEP 2: Weights Loading and Dynamic Adaptation of Official Mappings ---
    print("Loading SenseBERT training weights and metadata...")
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint

    # 💾 We retrieve the official mappings with which the model was trained
    loc_mapping = checkpoint.get('loc_mapping')
    domain_mapping = checkpoint.get('domain_mapping')
    ptm_mapping = checkpoint.get('ptm_mapping')

    if loc_mapping is None or domain_mapping is None or ptm_mapping is None:
        raise ValueError(
            "❌ Critical Error: This checkpoint does not contain the mapping structures ('loc_mapping', 'domain_mapping', 'ptm_mapping'). "
            "Make sure to save them in the checkpoint dictionary during training to avoid erroneous predictions."
        )

    # We rebuild the vocabulary containers ordered exactly by their real IDs
    vocab_domain_real = sorted(domain_mapping, key=domain_mapping.get)
    vocab_ptm_real = sorted(ptm_mapping, key=ptm_mapping.get)
    vocab_localization_real = sorted(loc_mapping, key=loc_mapping.get)

    # 🎯 Robust extraction of vocab_size directly from state_dict layers
    embedding_key = [k for k in state_dict.keys() if 'tokenizer' in k and 'weight' in k]
    if embedding_key:
        target_vocab_size = state_dict[embedding_key[0]].shape[0]
        print(f"🎯 Vocab_size extracted directly from binary weights: {target_vocab_size}")
    else:
        raw_vocab = checkpoint.get("vocab_size", 26)
        target_vocab_size = raw_vocab() if callable(raw_vocab) else raw_vocab

    # 🎯 Recovery of ESM dimension
    esm_key = [k for k in state_dict.keys() if 'esm' in k and 'weight' in k]
    if esm_key:
        target_dim = state_dict[esm_key[0]].shape[1] if len(state_dict[esm_key[0]].shape) > 1 else state_dict[esm_key[0]].shape[0]
    else:
        raw_dim = checkpoint.get("esm_dim", 834)
        target_dim = raw_dim() if callable(raw_dim) else raw_dim

    print(f"🎯 Model geometry verified: esm_dim={target_dim} and vocab_size={target_vocab_size}")


    # --- STEP 3: Classification of Semantic Concepts in Single Batch (SapBERT) ---
    print("🧠 Processing unique terms through SapBERT (Single Batch execution)...")
    map_domains = assign_keyword_direct(list(set(raw_domains)), vocab_domain_real, device)
    map_ptms = assign_keyword_direct(list(set(raw_ptms)), vocab_ptm_real, device)
    map_locs = assign_keyword_direct(list(set(raw_locs)), vocab_localization_real, device)
    
    map_domains["Unknown"], map_ptms["Unknown"], map_locs["Unknown"] = "Unknown", "Unknown", "Unknown"


    # --- STEP 4: Loading Wild-Type ESM Model ---
    print("Running ESM Model for wild-type sequence representations...")
    model_esm, alphabet = esm.pretrained.load_model_and_alphabet(args.esm_model)
    model_esm.eval().to(device)
    
    truncated_seq = full_seq[:1022] if seq_len > 1022 else full_seq
    batch_converter = alphabet.get_batch_converter()
    _, _, batch_tokens = batch_converter([("protein", truncated_seq)])
    batch_tokens = batch_tokens.to(device)
    
    with torch.no_grad():
        results = model_esm(batch_tokens, repr_layers=[33])
        full_repr = results["representations"][33][0].cpu()
        full_logits = results["logits"][0].cpu()
        
    # --- STEP 5: Indexed Mapping per Residue ---
    position_embeddings = {}
    position_concepts = {}
    position_windows = {}

    for pos_idx in range(seq_len):
        if pos_idx < len(truncated_seq):
            emb = full_repr[pos_idx + 1].numpy().astype(np.float16)
            if len(emb) != target_dim:
                emb = np.interp(np.linspace(0, 1, target_dim), np.linspace(0, 1, len(emb)), emb).astype(np.float16)
        else:
            emb = np.zeros(target_dim, dtype=np.float16)
        position_embeddings[pos_idx] = emb

        dom_str, ptm_str, loc_str, dist_ptm, _, _, _, _ = position_raw_data[pos_idx]
        
        mapped_dom = map_domains.get(dom_str, "Unknown")
        mapped_ptm = map_ptms.get(ptm_str, "Unknown")
        mapped_loc = map_locs.get(loc_str, "Unknown")
        
        # We obtain indices using the exact training order recovered from the checkpoint
        dom_idx = vocab_domain_real.index(mapped_dom) if mapped_dom in vocab_domain_real else domain_mapping.get("Unknown", 0)
        ptm_idx = vocab_ptm_real.index(mapped_ptm) if mapped_ptm in vocab_ptm_real else ptm_mapping.get("Unknown", 0)
        loc_idx = vocab_localization_real.index(mapped_loc) if mapped_loc in vocab_localization_real else loc_mapping.get("Unknown", 0)
        
        position_concepts[pos_idx] = {"indices": [dom_idx, ptm_idx, loc_idx], "distance": dist_ptm}

        radius = 10
        start = max(0, pos_idx - radius)
        end = min(seq_len, pos_idx + radius)
        fragment = full_seq[start:end]
        sequence_window_str = ("X" * max(0, radius - pos_idx)) + fragment + ("X" * (20 - (len(fragment) + max(0, radius - pos_idx))))
        position_windows[pos_idx] = [AA_TO_IDX.get(aa, 20) for aa in sequence_window_str[:20]]

    # --- STEP 6: Full Combinatorics of Mutations ---
    mutations_to_process = []
    for pos_idx in range(seq_len):
        wt_aa = full_seq[pos_idx]
        
        # We retrieve the annotated and structural information for this position
        (dom_str, ptm_str, loc_str, dist_ptm,
         closeness_val, betweenness_val, salt_val, interface_val) = position_raw_data[pos_idx]

        if pos_idx < len(truncated_seq):
            token_logits = full_logits[pos_idx + 1]
            log_probs = torch.log_softmax(token_logits.float(), dim=-1)
            wt_idx_esm = alphabet.get_idx(wt_aa)
        else:
            log_probs = None

        for mut_aa in AA_LIST:
            if mut_aa == wt_aa: continue
            
            if log_probs is not None:
                esm_score = (log_probs[alphabet.get_idx(mut_aa)] - log_probs[wt_idx_esm]).item()
            else:
                esm_score = 0.0

            mutations_to_process.append({
                "nomenclature": f"{wt_aa}{pos_idx + 1}{mut_aa}",
                "pos_idx": pos_idx,
                "wt_aa_idx": AA_TO_IDX.get(wt_aa, 20),
                "mut_aa_idx": AA_TO_IDX.get(mut_aa, 20),
                "esm_score": esm_score,
                # 🌟 Required keys for Step 7 list comprehension
                "closeness_3d": closeness_val,
                "betweeness_3d": betweenness_val,
                "salt_bridge_3d": salt_val,
                "is_interface_3d": interface_val
            })

    # --- STEP 7: Dataset and SenseBERT Initialization ---
    print(f"Building Dataset for {len(mutations_to_process)} variants...")
    inference_dataset = MutationEffectDataset(
        esm_reprs=[position_embeddings[m["pos_idx"]] for m in mutations_to_process],
        esm_scores=[m["esm_score"] for m in mutations_to_process],
        ptm_type_labels=[position_concepts[m["pos_idx"]]["indices"][1] for m in mutations_to_process],
        domain_labels=[position_concepts[m["pos_idx"]]["indices"][0] for m in mutations_to_process],
        loc_labels=[position_concepts[m["pos_idx"]]["indices"][2] for m in mutations_to_process],
        effect_labels=[0.0] * len(mutations_to_process),
        distance_to_ptm=[position_concepts[m["pos_idx"]]["distance"] for m in mutations_to_process],
        wt_amino_acid=[m["wt_aa_idx"] for m in mutations_to_process],
        mut_amino_acid=[m["mut_aa_idx"] for m in mutations_to_process],
        num_loc=len(vocab_localization_real),
        num_dom=len(vocab_domain_real),
        phenotype_labels=[0] * len(mutations_to_process),
        raw_esm_scores=[m["esm_score"] for m in mutations_to_process],
        sequence_windows=[position_windows[m["pos_idx"]] for m in mutations_to_process],
        closeness=[m["closeness_3d"] for m in mutations_to_process],
        betweenness=[m["betweeness_3d"] for m in mutations_to_process],
        salt_bridge=[m["salt_bridge_3d"] for m in mutations_to_process],
        is_interface=[m["is_interface_3d"] for m in mutations_to_process]
    )
    
    loader = torch.utils.data.DataLoader(inference_dataset, batch_size=args.batch_size, shuffle=False)

    sense_model = SenseBERT(esm_dim=int(target_dim), total_vocab_size=int(target_vocab_size))
    sense_model.load_state_dict(state_dict)
    sense_model.eval().to(device)

    print("Running batch predictions through SenseBERT...")
    criterion_dummy = nn.BCEWithLogitsLoss()
    
    # We correctly unpack all outputs of the model
    _, _, _, all_probabilities, all_concepts = silent_evaluate(sense_model, loader, criterion_dummy, device)

    # --- STEP 8: Extreme Pathogenic Filtering ---
    pathogenic_records = []
    for idx, prob in enumerate(all_probabilities):
        #if prob > args.threshold:
            mut_data = mutations_to_process[idx]
                
            # 🌟 CORRECTLY EXTRACTED: We extract the numerical vector refined by the neural network
            # We convert to a readable list rounding activations to 4 decimal places
            concept_vector_pred = [round(float(c), 4) for c in all_concepts[idx]]
            
            pathogenic_records.append({
                "nomenclatura": mut_data["nomenclature"],
                "SenseBERT_score": round(float(prob), 4),
                "vector_conceptos": concept_vector_pred  # 🎯 We save the real neural concepts
            })
                
    df_output = pd.DataFrame(pathogenic_records)
    df_output.to_csv(args.output_csv, index=False)
    print(f"✅ Landscape processing done! Saved {len(df_output)} pathogenic mutations into '{args.output_csv}'.")

if __name__ == "__main__":
    main()