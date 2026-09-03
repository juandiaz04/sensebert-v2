#!/usr/bin/env python3
"""
model.py
===========================================================================
Script containing the SenseBERT model and dataset architecture.

Author: Juan Díaz Lara, Alejandro Rodríguez González, Ernestina Menasalvas Ruiz, Paloma Tejera Nevado
Contact: juan.diaz.lara@alumnos.upm.es
Groups: Medical Data Analytics Laboratory (MEDAL), Universidad Politécnica de Madrid (UPM)
License: MIT License
Version: 1.0
Maintainer: Juan Díaz Lara
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MutationEffectDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        esm_reprs,
        esm_scores,
        ptm_type_labels,
        domain_labels,
        loc_labels,
        effect_labels,
        distance_to_ptm,
        wt_amino_acid,
        mut_amino_acid,
        num_loc,
        num_dom,
        phenotype_labels,
        raw_esm_scores,
        sequence_windows,
        closeness,
        betweenness,
        salt_bridge,
        is_interface,
    ):
        self.esm_reprs = torch.tensor(np.stack(esm_reprs)).float()
        self.esm_scores = torch.tensor(esm_scores).float()
        self.raw_esm_scores = torch.tensor(raw_esm_scores).float()

        # Transform categorical labels to NumPy arrays
        loc_arr = np.array(loc_labels)
        dom_arr = np.array(domain_labels)
        ptm_arr = np.array(ptm_type_labels)

        if hasattr(distance_to_ptm, "tolist"):
            raw_dist_list = distance_to_ptm.tolist()
        else:
            raw_dist_list = list(distance_to_ptm)

        # Handle NaN and infinite values (maximum distance allowed for the model is 999 residues)
        clean_dist = []
        for val in raw_dist_list:
            if val != val or val is None or str(val).strip().lower() == "nan":
                clean_dist.append(999.0)
            else:
                clean_dist.append(float(val))

        # Convert numeric distance to Torch tensor
        self.distance_to_ptm = torch.tensor(clean_dist).float()

        # Apply index offset for known values across vocabularies
        dom_arr = np.where(dom_arr > 0, dom_arr + num_loc, 0)
        ptm_arr = np.where(ptm_arr > 0, ptm_arr + num_loc + num_dom, 0)

        # Convert categorical variables to Torch tensors
        self.loc_labels = torch.tensor(loc_arr).long()
        self.domain_labels = torch.tensor(dom_arr).long()
        self.ptm_type_idx = torch.tensor(ptm_arr).long()
        self.wt_amino_acid = torch.tensor(wt_amino_acid).long()
        self.mut_amino_acid = torch.tensor(mut_amino_acid).long()
        self.phenotype_labels = torch.tensor(phenotype_labels).long()
        self.effect_labels = torch.tensor(effect_labels).float()
        self.sequence_windows = torch.tensor(sequence_windows).long()

        self.wt_features_3d = torch.tensor(
            [closeness, betweenness, salt_bridge, is_interface], dtype=torch.float32
        )

    def __len__(self):
        return len(self.effect_labels)  # Number of mutations in the dataset

    def __getitem__(self, idx):
        return {
            "esm_repr": self.esm_reprs[idx],
            "esm_score": self.esm_scores[idx],
            "raw_esm_score": self.raw_esm_scores[idx],
            "ptm_type": self.ptm_type_idx[idx],
            "loc_label": self.loc_labels[idx],
            "domain_label": self.domain_labels[idx],
            "wt_aa": self.wt_amino_acid[idx],
            "mut_aa": self.mut_amino_acid[idx],
            "distance_to_ptm": self.distance_to_ptm[idx],
            "phenotype_label": self.phenotype_labels[idx],
            "effect_label": self.effect_labels[idx],
            "sequence_window": self.sequence_windows[idx],
            "wt_features_3d": self.wt_features_3d[:, idx],  # 3D features for the wild-type residue
        }


def get_blosum62_tensor():
    """
    Returns a (21, 21) tensor representing the BLOSUM62 substitution matrix for amino acids.
    The order of amino acids is:
    ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V', 'X']
    """
    blosum_data = [
        [ 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0],  # A
        [-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3],  # R
        [-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3],  # N
        [-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3],  # D
        [ 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],  # C
        [-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2],  # Q
        [-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2],  # E
        [ 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3],  # G
        [-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3],  # H
        [-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3],  # I
        [-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1],  # L
        [-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2],  # K
        [-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1],  # M
        [-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1],  # F
        [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2],  # P
        [ 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2],  # S
        [ 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  4, -2, -2,  0],  # T
        [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3],  # W
        [-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1],  # Y
        [ 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4],  # V
    ]
    blosum_tensor = torch.tensor(blosum_data, dtype=torch.float32)
    blosum_tensor = (blosum_tensor - blosum_tensor.min()) / (blosum_tensor.max() - blosum_tensor.min())

    final_matrix = torch.full((21, 21), 0.5, dtype=torch.float32)
    final_matrix[:20, :20] = blosum_tensor
    return final_matrix


class SenseBERT(nn.Module):
    def __init__(
        self,
        esm_dim,
        total_vocab_size,
        num_amino_acids=21,
        d_model=64,
        nhead=4,
        num_layers=3,
        use_blosum_init=False,
    ):
        super().__init__()
        self.d_model = d_model
        self._esm_dim = esm_dim
        self._total_vocab_size = total_vocab_size

        self.global_tokenizer = nn.Embedding(total_vocab_size, d_model)
        self.aa_embedding = nn.Embedding(num_amino_acids, d_model)

        if use_blosum_init:
            print("Starting with BLOSUM62 initialization for amino acid embeddings...")
            with torch.no_grad():
                B = get_blosum62_tensor()
                U, S, V = torch.svd(B)
                blosum_vectors = U * torch.sqrt(S)
                initial_weights = torch.randn(num_amino_acids, d_model) * 0.02
                initial_weights[:, :21] = blosum_vectors
                self.aa_embedding.weight.copy_(initial_weights)

        # Physical attributes of amino acids: [Molecular Weight, Net Charge, Solvent Accessibility]
        physical_properties = torch.tensor(
            [
                [92,   0.0,  67],  # A
                [225,  1.0, 196],  # R
                [135,  0.0, 113],  # N
                [125, -1.0, 106],  # D
                [106,  0.0, 104],  # C
                [161,  0.0, 144],  # Q
                [155, -1.0, 138],  # E
                [66,   0.0,   0],  # G
                [167,  1.0, 151],  # H
                [169,  0.0, 140],  # I
                [168,  0.0, 137],  # L
                [171,  1.0, 167],  # K
                [171,  0.0, 160],  # M
                [203,  0.0, 175],  # F
                [129,  0.0, 105],  # P
                [99,   0.0,  80],  # S
                [122,  0.0, 102],  # T
                [240,  0.0, 217],  # W
                [203,  0.0, 187],  # Y
                [142,  0.0, 117],  # V
                [
                    np.mean([92, 225, 135, 125, 106, 161, 155, 66, 167, 169, 168, 171, 171, 203, 129, 99, 122, 240, 203, 142]),
                    0.0,
                    np.mean([67, 196, 113, 106, 104, 144, 138, 0, 151, 140, 137, 167, 160, 175, 105, 80, 102, 217, 187, 117]),
                ],  # X (Padding / Neutral unknown)
            ],
            dtype=torch.float32,
        )

        # MinMax normalization
        physical_properties[:, 0] = (physical_properties[:, 0] - physical_properties[:, 0].min()) / (physical_properties[:, 0].max() - physical_properties[:, 0].min())
        physical_properties[:, 1] = (physical_properties[:, 1] - physical_properties[:, 1].min()) / (physical_properties[:, 1].max() - physical_properties[:, 1].min())
        physical_properties[:, 2] = (physical_properties[:, 2] - physical_properties[:, 2].min()) / (physical_properties[:, 2].max() - physical_properties[:, 2].min())
        self.register_buffer("aa_physical_features", physical_properties)

        # Combination of amino acid embeddings and physical features
        self.wt_aa_fusion = nn.Sequential(
            nn.Linear(d_model + 7, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(0.2),
        )

        self.mut_aa_fusion = nn.Sequential(
            nn.Linear(d_model + 3, d_model),  # Without AlphaFold 3D features
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(0.2),
        )

        self.esm_projection = nn.Sequential(
            nn.Linear(esm_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(0.3),
        )

        self.dist_projection = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(0.2),
        )
        self.score_projection = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(0.3),
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        self.input_norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.2,
            activation="gelu",
            batch_first=True,
        )
        self.bert_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(d_model)

        self.concept_layer = nn.Linear(d_model, 5)
        self.concept_norm = nn.LayerNorm(5)
        self.output_layer = nn.Linear(5, 1)

    def esm_dim(self):
        return self._esm_dim

    def total_vocab_size(self):
        return self._total_vocab_size

    def forward(
        self,
        esm_repr,
        esm_score,
        ptm_type,
        loc_label,
        domain_label,
        wt_aa,
        mut_aa,
        distance_to_ptm,
        sequence_window,
        wt_features_3d,
    ):
        batch_size = esm_repr.size(0)

        # Global feature projections
        proj_esm = self.esm_projection(esm_repr)
        proj_dist = self.dist_projection(distance_to_ptm.unsqueeze(1).float())
        proj_score = self.score_projection(esm_score.unsqueeze(1).float())

        proj_dist = nn.functional.layer_norm(proj_dist, [self.d_model])
        proj_score = nn.functional.layer_norm(proj_score, [self.d_model])

        meta_tokens = torch.stack([loc_label, domain_label, ptm_type], dim=1)
        emb_meta = self.global_tokenizer(meta_tokens)

        # 1. Retrieve base categorical embeddings
        raw_emb_wt = self.aa_embedding(wt_aa)
        raw_emb_mut = self.aa_embedding(mut_aa)
        raw_emb_window = self.aa_embedding(sequence_window)

        # 2. Retrieve physical features per residue
        phys_wt = self.aa_physical_features[wt_aa]
        phys_mut = self.aa_physical_features[mut_aa]
        phys_window = self.aa_physical_features[sequence_window]

        # 3. Targeted concatenation (Physical + 3D vs Physical-only)
        feat_wt = torch.cat([raw_emb_wt, phys_wt, wt_features_3d], dim=-1)  # d_model + 3 + 4 = d_model + 7
        feat_mut = torch.cat([raw_emb_mut, phys_mut], dim=-1)               # d_model + 3
        feat_window = torch.cat([raw_emb_window, phys_window], dim=-1)     # d_model + 3

        # 4. Project fused features back to d_model
        emb_wt = self.wt_aa_fusion(feat_wt).unsqueeze(1)
        emb_mut = self.mut_aa_fusion(feat_mut).unsqueeze(1)
        emb_seq_window = self.mut_aa_fusion(feat_window)

        # Assemble sequence tokens for the BERT encoder
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        bert_input = torch.cat(
            [
                cls_tokens,
                proj_esm.unsqueeze(1),
                proj_dist.unsqueeze(1),
                proj_score.unsqueeze(1),
                emb_wt,
                emb_mut,
                emb_meta,
                emb_seq_window,
            ],
            dim=1,
        )

        bert_output = self.bert_encoder(bert_input)
        bert_output = self.layer_norm(bert_output)

        cls_representation = bert_output[:, 0, :]
        cls_representation_reg = F.dropout(cls_representation, p=0.2, training=self.training)

        concepts = self.concept_layer(cls_representation_reg)
        stable_concepts = self.concept_norm(concepts)
        logits = self.output_layer(stable_concepts)

        return logits, concepts