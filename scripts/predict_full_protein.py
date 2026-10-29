import argparse
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import esm
from torch import nn
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

from sensebert.model import SenseBERT, free_objective_of
from sensebert.utils import MutationEffectDataset, compute_esm_score_stats, vocab_mapping, categorical_vocab_size
from sensebert.predict import fetch_uniprot_data, extract_structural_features, silent_evaluate, decide_structure, PTM_GRAPH_UNKNOWN
from sensebert.create_dataset import download_uniprot_features, esm_residue_outputs
from sensebert.protein_graph import residue_3d_values, build_protein_graph, sequence_window
from sensebert.ptm_graph_features import get_protein_ptm_graph_features
from sensebert.constants import AMINO_ACIDS as AA_LIST, AA_TO_IDX, VOCAB_DOMAIN, VOCAB_PTM, VOCAB_LOCALIZATION

class SafeEmbedding(nn.Module):
    def __init__(self, orig_emb):
        super().__init__()
        self.orig_emb = orig_emb
        self.num_embeddings = orig_emb.num_embeddings
        self.embedding_dim = orig_emb.embedding_dim
        self.weight = orig_emb.weight

    def forward(self, x):
        clamped_x = torch.clamp(x, 0, self.num_embeddings - 1)
        return self.orig_emb(clamped_x)

def assign_keyword_direct(text_list, vocab, device, batch_size=256):
    if not text_list:
        return {}
        
    model_name = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    
    def get_embeddings(texts):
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
    parser = argparse.ArgumentParser(description="Predict all possible single-point mutations for a protein using SenseBERT.")
    parser.add_argument('-p', '--protein', type=str, required=True, help="UniProt Accession or Entry Name")
    parser.add_argument('--esm_model', type=str, required=True, help="Path to local ESM model .pt file")
    parser.add_argument('--weights', type=str, required=True, help="Path to SenseBERT weights")
    parser.add_argument('--reference_pickle', type=str, required=True, help="Path to the full corpus PKL produced by create_dataset.py (must contain 'esm_score_raw'), used to reproduce the StandardScaler applied to esm_score at training time. esm_score is not fed to the model itself (see model.py) but is kept on a training-matched scale for diagnostics")
    parser.add_argument('--output_csv', type=str, default="pathogenic_landscape.csv", help="Output path for the filtered CSV")
    parser.add_argument('--threshold', type=float, default=0.5, help="Pathogenicity threshold to filter variants")
    parser.add_argument('--batch_size', type=int, default=64, help="Batch size for SenseBERT inference")
    parser.add_argument('--ptm_graph_radius', type=int, default=5, help="Hop-count radius for the ptm_graph_count_radius feature (default: 5)")
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'], default='cpu')
    return parser

def main():
    parser = create_batch_parser()
    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    print(f"Loading reference corpus for esm_score standardization: {args.reference_pickle}...")
    reference_df = pd.read_pickle(args.reference_pickle) if args.reference_pickle.endswith(('.pkl', 'pkl.gz')) else pd.read_csv(args.reference_pickle)
    esm_mean, esm_std = compute_esm_score_stats(reference_df)
    print(f"esm_score reference stats -> mean={esm_mean:.4f}, std={esm_std:.4f}")

    print(f"🧬 Fetching data for protein: {args.protein}...")
    full_seq, features, protein_name = fetch_uniprot_data(args.protein)
    if not full_seq:
        sys.exit(1)

    seq_len = len(full_seq)
    
    raw_domains, raw_ptms, raw_locs = [], [], []
    position_raw_data = {}
    
    print("Extracting 3D graph structural features...")
    # Same structure as training (create_dataset.choose_structure): the corpus decision if the
    # protein is in it, otherwise the criterion over every residue of the sequence
    struct_map_3d, uses_interface, structure_source = decide_structure(
        args.protein, reference_df, [f"{aa}{i + 1}" for i, aa in enumerate(full_seq)]
    )
    print(f"Structure: {structure_source}")

    print("Extracting graph-based PTM proximity features (hop-distance to every PTM on the protein)...")
    with tempfile.TemporaryDirectory(prefix="ptm_graph_") as ptm_work_dir:
        ptm_graph_map = get_protein_ptm_graph_features(args.protein, Path(ptm_work_dir), radius=args.ptm_graph_radius,
                                                       structure_source=structure_source)
    if ptm_graph_map is None:
        print("  no valid structure / PTM placement for PTM-graph features -- every position is 'unknown' (NaN)")
        ptm_graph_map = {}

    print("Extracting raw annotations per residue position...")
    for pos_idx in range(seq_len):
        v_begin = pos_idx + 1
        current_ptm, distance_to_ptm, current_domain, current_loc = extract_structural_features(features, v_begin)

        ptm_str = current_ptm or "Unknown"
        dom_str = current_domain or "Unknown"
        loc_str = current_loc or "Unknown"
        dist_ptm = distance_to_ptm  # inf = protein without PTM sites (flagged in SenseBERT)

        vals_3d = residue_3d_values(struct_map_3d, uses_interface, v_begin, full_seq[pos_idx])
        closeness_val = vals_3d["closeness_3d"]
        betweenness_val = vals_3d["betweenness_3d"]
        salt_val = vals_3d["salt_bridge_3d"]
        interface_val = vals_3d["is_interface_3d"]
        ptm_graph_vals = ptm_graph_map.get(v_begin, PTM_GRAPH_UNKNOWN)

        position_raw_data[pos_idx] = (
            dom_str, ptm_str, loc_str, dist_ptm,
            closeness_val, betweenness_val, salt_val, interface_val, ptm_graph_vals
        )
        
        if dom_str != "Unknown": raw_domains.append(dom_str)
        if ptm_str != "Unknown": raw_ptms.append(ptm_str)
        if loc_str != "Unknown": raw_locs.append(loc_str)

    print("Loading SenseBERT training weights and metadata...")
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint

    cleaned_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace("module.", "")
        cleaned_state_dict[name] = v
    state_dict = cleaned_state_dict

    # Same fixed constants.py-based indices used in training (utils.vocab_mapping)
    loc_mapping = vocab_mapping(VOCAB_LOCALIZATION)
    domain_mapping = vocab_mapping(VOCAB_DOMAIN)
    ptm_mapping = vocab_mapping(VOCAB_PTM)

    target_vocab_size = None
    for k, v in state_dict.items():
        if ('global_tokenizer' in k or 'tokenizer' in k or 'concept_embedding' in k or 'token_embedding' in k) and 'weight' in k:
            target_vocab_size = v.shape[0]
            break

    if target_vocab_size is None:
        for k, v in state_dict.items():
            if 'embedding' in k and 'weight' in k and len(v.shape) == 2:
                target_vocab_size = v.shape[0]
                break

    if target_vocab_size is None:
        raw_vocab = checkpoint.get("vocab_size", 26) if isinstance(checkpoint, dict) else 26
        target_vocab_size = raw_vocab() if callable(raw_vocab) else raw_vocab

    target_dim = None
    for k, v in state_dict.items():
        if 'esm_projection' in k and 'weight' in k and len(v.shape) == 2:
            target_dim = v.shape[1]
            break

    if target_dim is None:
        for k, v in state_dict.items():
            if 'esm' in k and 'weight' in k and len(v.shape) == 2:
                target_dim = v.shape[1]
                break

    if target_dim is None:
        raw_dim = checkpoint.get("esm_dim", 834) if isinstance(checkpoint, dict) else 834
        target_dim = raw_dim() if callable(raw_dim) else raw_dim

    print(f"🎯 Model geometry verified: esm_dim={target_dim} and vocab_size={target_vocab_size}")

    # Categorical indices are fixed by constants.py, so the checkpoint's tokenizer must
    # match them exactly; older checkpoints used data-dependent indices.
    if target_vocab_size != categorical_vocab_size():
        print(f"❌ Checkpoint vocabulary size {target_vocab_size} != {categorical_vocab_size()} expected from "
              "constants.py. The checkpoint was trained with other categorical indices; retrain it.")
        sys.exit(1)

    print("🧠 Processing unique terms through SapBERT (Single Batch execution)...")
    map_domains = assign_keyword_direct(list(set(raw_domains)), VOCAB_DOMAIN, device)
    map_ptms = assign_keyword_direct(list(set(raw_ptms)), VOCAB_PTM, device)
    map_locs = assign_keyword_direct(list(set(raw_locs)), VOCAB_LOCALIZATION, device)
    
    map_domains["Unknown"], map_ptms["Unknown"], map_locs["Unknown"] = "Unknown", "Unknown", "Unknown"

    print("Running ESM Model for wild-type sequence representations...")
    model_esm, alphabet = esm.pretrained.load_model_and_alphabet(args.esm_model)
    model_esm.eval().to(device)
    
    # Last ESM layer, each position on the same window as create_dataset.py: the whole
    # sequence if it fits in 1022 residues, otherwise a 1022-residue window centred on
    # the position (one ESM pass per distinct window -- up to ~seq_len - 1022 passes)
    repr_layer = model_esm.num_layers
    if seq_len > 1022:
        print(f"Protein longer than 1022 residues ({seq_len}): one ESM pass per position window, this may take a while...")
    esm_out = esm_residue_outputs(model_esm, alphabet, full_seq, range(1, seq_len + 1), repr_layer, device)
    esm_out_dim = next(iter(esm_out.values()))[0].shape[0]

    # The model consumes raw ESM representations (no PCA). A mismatch means the
    # checkpoint was trained on a different ESM model, or on the old PCA-reduced
    # embeddings -- there is no valid way to adapt the vector, so stop here.
    if esm_out_dim != target_dim:
        print(f"❌ ESM model gives {esm_out_dim}-dim embeddings but the checkpoint expects {target_dim}. "
              "Use the same ESM model as in training, or retrain the checkpoint (checkpoints from "
              "before the PCA removal expect PCA-reduced embeddings and cannot be used).")
        sys.exit(1)

    position_embeddings = {}
    position_concepts = {}
    position_windows = {}

    for pos_idx in range(seq_len):
        if pos_idx + 1 in esm_out:
            emb = esm_out[pos_idx + 1][0].numpy().astype(np.float16)
        else:
            emb = np.zeros(target_dim, dtype=np.float16)
        position_embeddings[pos_idx] = emb

        dom_str, ptm_str, loc_str, dist_ptm, _, _, _, _, _ = position_raw_data[pos_idx]
        
        mapped_dom = map_domains.get(dom_str, "Unknown")
        mapped_ptm = map_ptms.get(ptm_str, "Unknown")
        mapped_loc = map_locs.get(loc_str, "Unknown")
        
        dom_idx = domain_mapping.get(mapped_dom, 0)
        ptm_idx = ptm_mapping.get(mapped_ptm, 0)
        loc_idx = loc_mapping.get(mapped_loc, 0)
        
        position_concepts[pos_idx] = {"indices": [dom_idx, ptm_idx, loc_idx], "distance": dist_ptm}

        # Sequence window (same definition as training)
        position_windows[pos_idx] = [AA_TO_IDX.get(aa, 20) for aa in sequence_window(full_seq, pos_idx + 1)]

    mutations_to_process = []
    for pos_idx in range(seq_len):
        wt_aa = full_seq[pos_idx]
        
        (dom_str, ptm_str, loc_str, dist_ptm,
         closeness_val, betweenness_val, salt_val, interface_val, ptm_graph_vals) = position_raw_data[pos_idx]

        if pos_idx + 1 in esm_out:
            token_logits = esm_out[pos_idx + 1][1]
            log_probs = torch.log_softmax(token_logits.float(), dim=-1)
            wt_idx_esm = alphabet.get_idx(wt_aa)
        else:
            log_probs = None

        for mut_aa in AA_LIST:
            if mut_aa == wt_aa: continue
            
            if log_probs is not None:
                esm_score_raw = (log_probs[alphabet.get_idx(mut_aa)] - log_probs[wt_idx_esm]).item()
            else:
                esm_score_raw = 0.0

            # Standardize the SAME way create_dataset.py did before training (raw
            # log-likelihood-ratio -> z-score using the reference corpus' mean/std).
            # esm_score is not fed to the model (see model.py) but is kept on a
            # training-matched scale for diagnostics.
            esm_score = (esm_score_raw - esm_mean) / esm_std

            mutations_to_process.append({
                "nomenclature": f"{wt_aa}{pos_idx + 1}{mut_aa}",
                "pos_idx": pos_idx,
                "wt_aa_idx": AA_TO_IDX.get(wt_aa, 20),
                "mut_aa_idx": AA_TO_IDX.get(mut_aa, 20),
                "esm_score": esm_score,
                "esm_score_raw": esm_score_raw,
                "closeness_3d": closeness_val,
                "betweeness_3d": betweenness_val,
                "salt_bridge_3d": salt_val,
                "is_interface_3d": interface_val,
                "ptm_graph_features": list(ptm_graph_vals)
            })

    # Residue graph, only if the checkpoint was trained with it: built once for the protein,
    # on the same structure as the 3D features above (protein_graph.py)
    uses_graph = any(k.startswith("graph_encoder.") for k in state_dict)
    graph_kwargs = {}
    if uses_graph:
        print("Building residue graph...")
        residue_graph = build_protein_graph(
            full_seq, download_uniprot_features(args.protein), struct_map_3d, uses_interface, structure_source
        )
        graph_kwargs = dict(graph_store={args.protein: residue_graph},
                            protein_ids=[args.protein] * len(mutations_to_process),
                            residue_positions=[m["pos_idx"] + 1 for m in mutations_to_process])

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
        num_loc=len(loc_mapping) - 1,
        num_dom=len(domain_mapping) - 1,
        phenotype_labels=[0] * len(mutations_to_process),
        raw_esm_scores=[m["esm_score_raw"] for m in mutations_to_process],
        sequence_windows=[position_windows[m["pos_idx"]] for m in mutations_to_process],
        closeness=[m["closeness_3d"] for m in mutations_to_process],
        betweenness=[m["betweeness_3d"] for m in mutations_to_process],
        salt_bridge=[m["salt_bridge_3d"] for m in mutations_to_process],
        is_interface=[m["is_interface_3d"] for m in mutations_to_process],
        ptm_graph_features=[m["ptm_graph_features"] for m in mutations_to_process],
        **graph_kwargs,
    )

    loader = torch.utils.data.DataLoader(inference_dataset, batch_size=args.batch_size, shuffle=False)

    sense_model = SenseBERT(esm_dim=int(target_dim), total_vocab_size=int(target_vocab_size), use_graph=uses_graph,
                            free_objective=free_objective_of(state_dict))
    sense_model.load_state_dict(state_dict)

    if hasattr(sense_model, 'global_tokenizer') and isinstance(sense_model.global_tokenizer, nn.Embedding):
        sense_model.global_tokenizer = SafeEmbedding(sense_model.global_tokenizer)

    for name, module in list(sense_model.named_children()):
        if isinstance(module, nn.Embedding):
            setattr(sense_model, name, SafeEmbedding(module))

    def make_clamp_hook(max_val):
        def hook(module, inputs):
            if len(inputs) > 0 and isinstance(inputs[0], torch.Tensor):
                return (torch.clamp(inputs[0], 0, max_val),) + inputs[1:]
            return inputs
        return hook

    for module in sense_model.modules():
        if isinstance(module, nn.Embedding):
            module.register_forward_pre_hook(make_clamp_hook(module.num_embeddings - 1))

    sense_model.eval().to(device)

    print("Running batch predictions through SenseBERT...")
    criterion_dummy = nn.BCEWithLogitsLoss()
    
    _, _, _, all_probabilities, all_concepts = silent_evaluate(sense_model, loader, criterion_dummy, device)

    pathogenic_records = []
    for idx, prob in enumerate(all_probabilities):
        mut_data = mutations_to_process[idx]
        concept_vector_pred = [round(float(c), 4) for c in all_concepts[idx]]
        pathogenic_records.append({
            "nomenclatura": mut_data["nomenclature"],
            "SenseBERT_score": round(float(prob), 4),
            "vector_conceptos": concept_vector_pred
        })
            
    df_output = pd.DataFrame(pathogenic_records)
    df_output.to_csv(args.output_csv, index=False)
    print(f"✅ Landscape processing done! Saved {len(df_output)} pathogenic mutations into '{args.output_csv}'.")

if __name__ == "__main__":
    main()