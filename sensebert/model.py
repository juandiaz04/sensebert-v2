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

from sensebert.constants import (
    BLOSUM62_MATRIX, PHYSICAL_PROPERTIES, GRAPH_MAX_HOPS, GRAPH_MAX_NODES, GRAPH_SEQ_OFFSET_CLIP,
    SEQUENCE_WINDOW_SIZE, AA_TO_IDX, VOCAB_DOMAIN, VOCAB_LOCALIZATION, VOCAB_PTM,
)
from sensebert.protein_graph import extract_neighborhood, NUM_ANNOT_COLS, NUM_3D_COLS, NUM_EDGE_FEATURES, PAD_AA

# Training objective of the "free" concept neurons (the ones that do not feed the binary head):
#   recon -- regress the 4 structural descriptors of the WT residue (closeness, betweenness,
#            salt bridge, interface). Note these are also model inputs (WT token, graph nodes).
#   mlm   -- self-supervised: one context token is masked and the free neurons must recover
#            it (masked language modeling). No external tool or label is involved.
#   none  -- no own objective: only the batch-level penalties of utils.loss_fn (ablation).
FREE_OBJECTIVES = ["recon", "mlm", "none"]

# Ignore index of the MLM targets (samples without a masked token)
MLM_IGNORE_INDEX = -100


def free_objective_of(state_dict):
    """Free-neuron objective a checkpoint was trained with, read from its weights, so the
    scripts that load a checkpoint rebuild the same heads (older checkpoints -> 'recon')."""
    if any(k.startswith("mlm_head.") for k in state_dict):
        return "mlm"
    if any(k.startswith("reconstruction_head.") for k in state_dict):
        return "recon"
    return "none"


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
        ptm_graph_features,
        graph_store=None,
        protein_ids=None,
        residue_positions=None,
        graph_max_hops=GRAPH_MAX_HOPS,
        graph_max_nodes=GRAPH_MAX_NODES,
        graph_offset_clip=GRAPH_SEQ_OFFSET_CLIP,
    ):
        # Residue graph (protein_graph.py): optional. With a graph store, every item also
        # carries the padded neighbourhood of its mutated residue under "graph", built on
        # the fly (cheap: a BFS over a few dozen residues) instead of precomputed per row.
        self.graph_store = graph_store
        if graph_store is not None:
            if protein_ids is None or residue_positions is None:
                raise ValueError("graph_store requires protein_ids and residue_positions")
            self.protein_ids = list(protein_ids)
            self.residue_positions = [int(p) for p in residue_positions]
            self.graph_cfg = dict(max_hops=graph_max_hops, max_nodes=graph_max_nodes, offset_clip=graph_offset_clip)

        self.esm_reprs = torch.tensor(np.stack(esm_reprs)).float()
        self.esm_scores = torch.tensor(esm_scores).float()
        self.raw_esm_scores = torch.tensor(raw_esm_scores).float()

        # [dist_min, count_in_radius, density] -- graph-hop-based PTM proximity
        # features (ptm_graph_features.py), complementary to the sequence-based
        # distance_to_ptm below, not a replacement for it.
        # PTM distances are kept AS-IS: finite = real value, inf = known "no PTM",
        # NaN = unknown (e.g. no valid structure). SenseBERT.forward turns inf/NaN into
        # indicator flags, so they must not be replaced by a numeric sentinel here.
        self.ptm_graph_features = torch.tensor(np.asarray(ptm_graph_features, dtype=float), dtype=torch.float32)

        # Transform categorical labels to NumPy arrays
        loc_arr = np.array(loc_labels)
        dom_arr = np.array(domain_labels)
        ptm_arr = np.array(ptm_type_labels)

        if hasattr(distance_to_ptm, "tolist"):
            raw_dist_list = distance_to_ptm.tolist()
        else:
            raw_dist_list = list(distance_to_ptm)

        # Same three-state convention as ptm_graph_features (None -> NaN = unknown)
        self.distance_to_ptm = torch.tensor(
            [float("nan") if v is None else float(v) for v in raw_dist_list], dtype=torch.float32
        )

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

        # NaN = no valid structure for the residue (imputed + flagged in forward,
        # masked out of the reconstruction loss)
        self.wt_features_3d = torch.tensor(
            np.asarray([closeness, betweenness, salt_bridge, is_interface], dtype=float), dtype=torch.float32
        )

    def __len__(self):
        return len(self.effect_labels)  # Number of mutations in the dataset

    def __getitem__(self, idx):
        item = {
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
            "ptm_graph_features": self.ptm_graph_features[idx],
        }
        if self.graph_store is not None:
            item["graph"] = extract_neighborhood(
                self.graph_store.get(self.protein_ids[idx]), self.residue_positions[idx],
                int(self.wt_amino_acid[idx]), **self.graph_cfg,
            )
        return item


def get_blosum62_tensor():
    """
    Returns a (21, 21) tensor representing the BLOSUM62 substitution matrix for amino acids.
    The order of amino acids is:
    ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y', 'V', 'X']

    The raw log-odds scores are returned on purpose. Their sign is the signal (a
    substitution being more or less likely than chance), so rescaling the matrix to a
    non-negative range would throw it away and leave a large constant offset behind.
    The 'X' row/column (unknown residue) is 0, i.e. log-odds of "no information".
    """
    blosum_tensor = torch.tensor(BLOSUM62_MATRIX, dtype=torch.float32)

    final_matrix = torch.zeros((21, 21), dtype=torch.float32)
    final_matrix[:20, :20] = blosum_tensor
    return final_matrix


# Groups of SenseBERT's fixed input tokens that can be excluded for ablations
# (SenseBERT(dropped_tokens=...), train.py --drop-tokens). Order of the fixed tokens:
# [CLS, ESM, PTM distances, WT, MUT, localization, domain, PTM type, window_1..window_N].
TOKEN_GROUP_NAMES = ["esm", "ptm_distance", "wt", "mut", "localization", "domain", "ptm_type", "window"]


def token_group_indices(window_size):
    """{group name: positions in the fixed token sequence}. CLS (position 0) is never droppable."""
    groups = {name: [i + 1] for i, name in enumerate(TOKEN_GROUP_NAMES[:-1])}
    groups["window"] = list(range(8, 8 + window_size))
    return groups


class GraphAttentionLayer(nn.Module):
    """Multi-head attention restricted to the residue graph's edges (a GAT-style graph
    transformer layer): each node attends only to its contacts (and itself), with a
    learned per-head bias from the edge features (side-chain center of mass distance, "edge without
    distance" flag of the sequence-chain fallback, sequence separation).
    Post-norm residual + feed-forward, like nn.TransformerEncoderLayer."""

    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        assert d_model % nhead == 0
        self.nhead, self.head_dim = nhead, d_model // nhead
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.edge_bias = nn.Sequential(nn.Linear(NUM_EDGE_FEATURES, 16), nn.GELU(), nn.Linear(16, nhead))
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 4, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, adj, edge_feats):
        B, N, D = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)  # each [B, H, N, hd]
        scores = (q @ k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        scores = scores + self.edge_bias(edge_feats).permute(0, 3, 1, 2)
        # adj always has self loops (also on padding rows), so no row is fully masked
        scores = scores.masked_fill(~adj.unsqueeze(1), float("-inf"))
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        h = self.norm1(h + self.dropout(self.out_proj(out)))
        return self.norm2(h + self.dropout(self.ffn(h)))


class ResidueGraphEncoder(nn.Module):
    """Encodes the neighbourhood graph of the mutated residue (protein_graph.py) into one
    d_model vector per node, WITHOUT ESM: node features are the amino acid (SenseBERT's
    shared aa_embedding + physical properties), UniProt site/topology annotations, the
    3D features + pLDDT (standardized; NaN imputed and flagged) and whether the graph
    comes from a structure; positions are the hop distance and sequence offset to the
    mutated residue. The node vectors are fed to SenseBERT's transformer as extra tokens,
    so the ESM token can attend to every neighbour directly."""

    def __init__(self, d_model, nhead=4, num_layers=2, max_hops=GRAPH_MAX_HOPS,
                 offset_clip=GRAPH_SEQ_OFFSET_CLIP, graph_3d_mean=None, graph_3d_std=None):
        super().__init__()
        self.max_hops = max_hops
        if graph_3d_mean is None:
            graph_3d_mean = torch.zeros(NUM_3D_COLS)
        if graph_3d_std is None:
            graph_3d_std = torch.ones(NUM_3D_COLS)
        self.register_buffer("graph_3d_mean", torch.as_tensor(graph_3d_mean, dtype=torch.float32))
        self.register_buffer("graph_3d_std", torch.as_tensor(graph_3d_std, dtype=torch.float32))

        # aa embedding + 3 physical + annotations + 3D (standardized) + 3D unknown flags + structural flag
        in_dim = d_model + 3 + NUM_ANNOT_COLS + 2 * NUM_3D_COLS + 1
        self.input_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.hop_embedding = nn.Embedding(max_hops + 1, d_model)
        self.offset_embedding = nn.Embedding(2 * offset_clip + 1, d_model)
        self.offset_clip = offset_clip
        self.layers = nn.ModuleList([GraphAttentionLayer(d_model, nhead) for _ in range(num_layers)])

    def forward(self, graph, aa_embedding, aa_physical_features):
        aa = graph["aa"].long()
        B, N = aa.shape

        x3d = graph["x3d"].float()
        missing = torch.isnan(x3d)
        x3d = torch.where(missing, torch.zeros_like(x3d), (x3d - self.graph_3d_mean) / self.graph_3d_std)
        structural = graph["structural"].float().view(B, 1, 1).expand(B, N, 1)

        feats = torch.cat([
            aa_embedding(aa), aa_physical_features[aa], graph["annot"].float(),
            x3d, missing.float(), structural,
        ], dim=-1)
        h = (self.input_proj(feats)
             + self.hop_embedding(graph["hop"].long().clamp(0, self.max_hops))
             + self.offset_embedding(graph["seq_off"].long()))

        adj = graph["adj"].bool()
        dist = graph["edge_dist"].float()
        no_dist = adj & torch.isnan(dist)
        dist = torch.where(torch.isnan(dist), torch.zeros_like(dist), dist) / 10.0
        off = graph["seq_off"].float()
        seq_sep = (off.unsqueeze(2) - off.unsqueeze(1)).abs() / (2 * self.offset_clip)
        edge_feats = torch.stack([dist, no_dist.float(), seq_sep], dim=-1)

        for layer in self.layers:
            h = layer(h, adj, edge_feats)
        return h  # [B, N, d_model]; padding rows are ignored downstream via node_mask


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
        concept_dim=12,
        binary_concept_dim=5,
        recon_mean=None,
        recon_std=None,
        esm_mean=None,
        esm_std=None,
        ptm_dist_mean=None,
        ptm_dist_std=None,
        window_size=SEQUENCE_WINDOW_SIZE,
        use_graph=False,
        graph_3d_mean=None,
        graph_3d_std=None,
        graph_num_layers=2,
        graph_max_hops=GRAPH_MAX_HOPS,
        dropped_tokens=None,
        free_objective="recon",
        mlm_prob=0.5,
    ):
        super().__init__()
        self.d_model = d_model
        self._esm_dim = esm_dim
        self._total_vocab_size = total_vocab_size
        if free_objective not in FREE_OBJECTIVES:
            raise ValueError(f"Unknown free_objective {free_objective!r}; valid: {FREE_OBJECTIVES}")
        self.free_objective = free_objective
        self.mlm_prob = mlm_prob
        self.window_size = window_size
        self.num_amino_acids = num_amino_acids

        assert binary_concept_dim <= concept_dim, "binary_concept_dim no puede superar concept_dim"
        self.concept_dim = concept_dim
        self.binary_concept_dim = binary_concept_dim
        self.free_concept_dim = concept_dim - binary_concept_dim

        # Reconstruction target order: [closeness_3d, betweenness_3d, salt_bridge_3d,
        # is_interface_3d]. esm_score and distance_to_ptm were deliberately dropped from
        # this target: esm_score in particular is itself one of the strongest raw
        # pathogenicity predictors (see the ESM benchmarking discussion), so reconstructing
        # it actively re-encodes "how pathogenic" into the neurons that are meant to be free
        # from that signal -- measured empirically as a 0.707 Spearman between the free-neuron
        # PC1 and SenseBERT_score, only modestly below the 0.885 of the full concept vector.
        # These 4 purely structural/context features are far less collinear with pathogenicity.
        # Stats are computed once from the TRAIN split (utils.compute_recon_stats) and passed
        # in at construction time; they are registered as buffers so they travel with the
        # checkpoint like aa_physical_features.
        if recon_mean is None:
            recon_mean = torch.zeros(4)
        if recon_std is None:
            recon_std = torch.ones(4)
        self.register_buffer("recon_mean", recon_mean.float())
        self.register_buffer("recon_std", recon_std.float())

        # Input standardization stats, also fit on the TRAIN split only and stored as
        # buffers (utils.compute_input_stats): per-dimension ESM embedding stats, and the
        # stats of the 4 log1p PTM-distance values (real values only, see
        # encode_ptm_distances). Defaults = identity (no standardization).
        self.register_buffer("esm_mean", torch.zeros(esm_dim) if esm_mean is None else torch.as_tensor(esm_mean).float())
        self.register_buffer("esm_std", torch.ones(esm_dim) if esm_std is None else torch.as_tensor(esm_std).float())
        self.register_buffer("ptm_dist_mean", torch.zeros(4) if ptm_dist_mean is None else torch.as_tensor(ptm_dist_mean).float())
        self.register_buffer("ptm_dist_std", torch.ones(4) if ptm_dist_std is None else torch.as_tensor(ptm_dist_std).float())

        self.global_tokenizer = nn.Embedding(total_vocab_size, d_model)
        self.aa_embedding = nn.Embedding(num_amino_acids, d_model)

        if use_blosum_init:
            print("Starting with BLOSUM62 initialization for amino acid embeddings...")
            with torch.no_grad():
                B = get_blosum62_tensor()
                # Double-centre before factorising: on a log-odds matrix a constant
                # offset otherwise soaks up the leading singular direction, spending it
                # on a near-constant vector that carries no per-residue signal.
                B = B - B.mean(0, keepdim=True) - B.mean(1, keepdim=True) + B.mean()
                U, S, _ = torch.linalg.svd(B)
                blosum_vectors = U * torch.sqrt(S)
                # Match the scale of the random tail, so the 21 BLOSUM dimensions don't
                # start an order of magnitude larger than the remaining d_model - 21.
                blosum_vectors = blosum_vectors * (0.02 / blosum_vectors.std())
                initial_weights = torch.randn(num_amino_acids, d_model) * 0.02
                initial_weights[:, :21] = blosum_vectors
                self.aa_embedding.weight.copy_(initial_weights)

        # Physical attributes of amino acids: [Molecular Weight, Net Charge, Solvent Accessibility],
        # sourced from constants.PHYSICAL_PROPERTIES (same A,R,N,...,V order as constants.AA_TO_IDX).
        # The 'X' row (padding/neutral unknown) isn't a real amino acid, so it's derived here as
        # the mean of the 20 real rows rather than stored as raw data.
        mw_col = [row[0] for row in PHYSICAL_PROPERTIES]
        sasa_col = [row[2] for row in PHYSICAL_PROPERTIES]
        physical_properties = torch.tensor(
            PHYSICAL_PROPERTIES + [[float(np.mean(mw_col)), 0.0, float(np.mean(sasa_col))]],  # X
            dtype=torch.float32,
        )

        # MinMax normalization
        physical_properties[:, 0] = (physical_properties[:, 0] - physical_properties[:, 0].min()) / (physical_properties[:, 0].max() - physical_properties[:, 0].min())
        physical_properties[:, 1] = (physical_properties[:, 1] - physical_properties[:, 1].min()) / (physical_properties[:, 1].max() - physical_properties[:, 1].min())
        physical_properties[:, 2] = (physical_properties[:, 2] - physical_properties[:, 2].min()) / (physical_properties[:, 2].max() - physical_properties[:, 2].min())
        self.register_buffer("aa_physical_features", physical_properties)

        # Combination of amino acid embeddings and physical features
        # d_model + 3 physical + 4 standardized 3D features + 4 "3D feature unknown" flags
        self.wt_aa_fusion = nn.Sequential(
            nn.Linear(d_model + 11, d_model),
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

        # 2-layer MLP instead of a single linear compression: esm_dim (e.g. 1280 for
        # ESM-1v) collapsing straight to d_model in one step was the tightest
        # information bottleneck in the whole architecture -- an intermediate
        # d_model*4 layer (same width convention as the transformer's own FFN
        # below) preserves more of the ESM representation before the final squeeze.
        self.esm_projection = nn.Sequential(
            nn.Linear(esm_dim, d_model * 4),
            nn.GELU(),
            nn.LayerNorm(d_model * 4),
            nn.Dropout(0.3),
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(0.3),
        )

        # 1 (sequence-based Distance_to_Nearest_PTM) + 3 (graph-hop-based
        # ptm_graph_dist_min/count_radius/density from ptm_graph_features.py) --
        # complementary, not redundant: the sequence distance may still carry
        # signal in disordered regions where the 3D structure is low-confidence.
        # + 4 flags: {sequence, graph} x {no PTM, unknown} (see encode_ptm_distances)
        self.dist_projection = nn.Sequential(
            nn.Linear(8, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Dropout(0.2),
        )
        # NOTE: esm_score is deliberately NOT an input to the architecture (no
        # score_projection / token here) -- ablation to check whether esm_repr
        # alone (representation transfer) is enough, without also injecting
        # ESM's own derived WT->MUT log-likelihood comparison as a shortcut.
        # esm_score/esm_score_raw are still tracked in MutationEffectDataset and
        # the dataframe pipeline for diagnostics (explainability tree, PC1
        # correlation checks, benchmarking.ipynb) -- just never fed to forward().

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        # Learned embedding per input slot: [CLS, ESM, distances, WT, MUT, loc, domain,
        # PTM, window_1..window_N]. The encoder is permutation-invariant, so without it
        # the mutant token was identical to any window residue of the same amino acid,
        # the three meta tokens were indistinguishable when they shared the Unknown row,
        # and the window lost its order (each window slot = a fixed sequence offset
        # from the mutated residue).
        self.num_tokens = 8 + window_size
        self.slot_embedding = nn.Parameter(torch.zeros(1, self.num_tokens, d_model))
        nn.init.normal_(self.slot_embedding, std=0.02)

        # Ablation: fixed tokens excluded from attention (masked as keys, like padding),
        # so the model is trained -- and later evaluated -- without that information.
        # A buffer, so it travels with the checkpoint: valid_binary.py / predict.py apply
        # the same exclusion just by loading the weights.
        groups = token_group_indices(window_size)
        token_drop_mask = torch.zeros(self.num_tokens, dtype=torch.bool)
        for name in dropped_tokens or []:
            if name not in groups:
                raise ValueError(f"Unknown token group {name!r}; valid: {TOKEN_GROUP_NAMES}")
            token_drop_mask[groups[name]] = True
        self.register_buffer("token_drop_mask", token_drop_mask)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.2,
            activation="gelu",
            batch_first=True,
        )
        # enable_nested_tensor=False: same numerics with and without the graph's padding mask
        self.bert_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.layer_norm = nn.LayerNorm(d_model)

        # Optional residue graph of the mutated residue's 3D neighbourhood (no ESM inside):
        # its node vectors are appended to the transformer input as extra tokens, marked
        # with their own token-type embedding (positions inside the graph are already
        # encoded by ResidueGraphEncoder as hop distance / sequence offset).
        self.use_graph = use_graph
        if use_graph:
            self.graph_encoder = ResidueGraphEncoder(
                d_model, nhead=nhead, num_layers=graph_num_layers, max_hops=graph_max_hops,
                graph_3d_mean=graph_3d_mean, graph_3d_std=graph_3d_std,
            )
            self.graph_token_type = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.graph_token_type, std=0.02)
        else:
            self.graph_encoder = None

        self.concept_layer = nn.Linear(d_model, concept_dim)
        # Binary and free neurons are normalized SEPARATELY and WITHOUT a learnable
        # scale. A single LayerNorm over all of them mixed the two groups (free neurons
        # received gradient from the binary head through the shared mean/variance), and
        # a learnable (or pre-norm) scale let the loss penalties be satisfied by simply
        # shrinking the activations. The heads that follow are linear, so no
        # expressiveness is lost by dropping the affine parameters.
        assert binary_concept_dim >= 2, "binary_concept_dim debe ser >= 2 (LayerNorm sobre 1 neurona da siempre 0)"
        assert self.free_concept_dim != 1, "free_concept_dim debe ser 0 o >= 2 (LayerNorm sobre 1 neurona da siempre 0)"
        self.binary_concept_norm = nn.LayerNorm(binary_concept_dim, elementwise_affine=False)
        self.free_concept_norm = (
            nn.LayerNorm(self.free_concept_dim, elementwise_affine=False) if self.free_concept_dim > 0 else None
        )

        # Only `binary_concept_dim` neurons feed the pathogenicity head.
        # The remaining "free" neurons get no gradient from the binary task,
        # so left alone they would be free to collapse to noise. A
        # reconstruction head gives them their own label-free target
        # (structural/evolutionary features already available in the
        # forward pass), keeping them useful for variation orthogonal to
        # "how pathogenic" -- e.g. mechanism-related structure.
        self.output_layer = nn.Linear(binary_concept_dim, 1)

        self.reconstruction_head = None
        self.mlm_head = None
        if self.free_concept_dim > 0 and free_objective == "recon":
            self.reconstruction_head = nn.Sequential(
                nn.Linear(self.free_concept_dim, self.free_concept_dim * 2),
                nn.GELU(),
                # Targets: closeness_3d, betweenness_3d, salt_bridge_3d, is_interface_3d
                nn.Linear(self.free_concept_dim * 2, 4),
            )
        elif self.free_concept_dim > 0 and free_objective == "mlm":
            # Masked token: replaces the embedding of the token to recover (before the slot
            # embedding is added, so the encoder still knows WHICH slot is masked).
            self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.normal_(self.mask_token, std=0.02)
            # Input: the free neurons + one-hot of the masked slot (the question being asked).
            # Output: one shared label space = categorical vocabulary (domain / PTM type,
            # global indices) followed by the amino acids (window residues).
            self.mlm_head = nn.Sequential(
                nn.Linear(self.free_concept_dim + self.num_tokens, self.free_concept_dim * 4),
                nn.GELU(),
                nn.Linear(self.free_concept_dim * 4, total_vocab_size + num_amino_acids),
            )

    def esm_dim(self):
        return self._esm_dim

    # Input-standardization buffers added after the first checkpoints were trained
    _IDENTITY_STAT_BUFFERS = {"esm_mean": 0.0, "esm_std": 1.0, "ptm_dist_mean": 0.0, "ptm_dist_std": 1.0}

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Older checkpoints: missing input-standardization stats are filled with the
        identity (exactly what those models were trained with), and the weights of the
        never-used input_norm layer are dropped."""
        for name, value in self._IDENTITY_STAT_BUFFERS.items():
            state_dict.setdefault(prefix + name, torch.full_like(getattr(self, name), value))
        for key in [k for k in state_dict if k.startswith(prefix + "input_norm.")]:
            del state_dict[key]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def total_vocab_size(self):
        return self._total_vocab_size

    @staticmethod
    def ptm_distance_values(distance_to_ptm, ptm_graph_features):
        """[B] sequence distance + [B, 3] graph features -> ([B, 4] log1p values,
        [B, 4] "real value" mask, [B, 4] flags). Three-state convention for both
        distances: finite = real value, inf = known "no PTM" (protein without PTM sites /
        none reachable in the graph), NaN = unknown (UniProt fetch failed / no valid
        structure). Values: [log1p seq dist, log1p graph dist_min, log1p count,
        log1p density]; flags: [seq_no_ptm, seq_unknown, graph_no_ptm, graph_unknown].
        Shared with utils.compute_input_stats, so the stats match what forward() sees."""
        seq = distance_to_ptm.float().unsqueeze(1)
        graph = ptm_graph_features.float()

        seq_unknown = torch.isnan(seq)
        seq_no_ptm = torch.isinf(seq)
        graph_unknown = torch.isnan(graph[:, :1])
        graph_no_ptm = torch.isinf(graph[:, :1])

        # Non-finite entries are zeroed BEFORE log1p, so no NaN/inf reaches the network
        seq_val = torch.log1p(torch.where(torch.isfinite(seq), seq.clamp(min=0), torch.zeros_like(seq)))
        graph_val = torch.log1p(torch.where(torch.isfinite(graph), graph.clamp(min=0), torch.zeros_like(graph)))

        values = torch.cat([seq_val, graph_val], dim=1)
        # A graph row is real only when its dist_min is finite (inf/NaN make count and
        # density placeholders too)
        real = torch.cat([torch.isfinite(seq), torch.isfinite(graph[:, :1]).expand(-1, 3)], dim=1)
        flags = torch.cat([seq_no_ptm, seq_unknown, graph_no_ptm, graph_unknown], dim=1).float()
        return values, real, flags

    def encode_ptm_distances(self, distance_to_ptm, ptm_graph_features):
        """[B] sequence distance + [B, 3] graph features -> [B, 8] model input:
        the 4 log1p values standardized with the train stats (ptm_dist_mean/std), with
        both non-real states ("no PTM", unknown) set to 0 (= the train mean) and marked
        by their own flag, so no sentinel like 999 ever reaches the Linear layer."""
        values, real, flags = self.ptm_distance_values(distance_to_ptm, ptm_graph_features)
        values = (values - self.ptm_dist_mean) / self.ptm_dist_std
        values = torch.where(real, values, torch.zeros_like(values))
        return torch.cat([values, flags], dim=1)

    def encode_3d_features(self, wt_features_3d):
        """[B, 4] raw 3D features (NaN = no valid structure) -> standardized values
        with unknowns imputed to 0 (= the train mean) + [B, 4] "unknown" flags.
        Standardizing with the reconstruction stats also puts the four features on a
        common scale (betweenness ~1e-3 vs closeness ~0.2 when fed raw)."""
        missing = torch.isnan(wt_features_3d)
        x3d = (wt_features_3d - self.recon_mean) / self.recon_std
        x3d = torch.where(missing, torch.zeros_like(x3d), x3d)
        return x3d, missing.float()

    def sample_mlm_targets(self, domain_label, ptm_type, sequence_window):
        """Picks, for a random `mlm_prob` fraction of the batch, ONE context token to mask.
        Candidates: the domain and PTM-type tokens (when known, index > 0) and the window
        residues other than the mutated position (which is also the WT token) and padding.
        Localization is not a candidate: the membrane topology of every graph node already
        gives it away. Returns ([B] masked slot, -1 = none; [B] target in the head's label
        space, MLM_IGNORE_INDEX = none)."""
        B, device = domain_label.size(0), domain_label.device
        groups = token_group_indices(self.window_size)
        center = self.window_size // 2

        candidates = torch.zeros(B, self.num_tokens, dtype=torch.bool, device=device)
        candidates[:, groups["domain"][0]] = domain_label > 0
        candidates[:, groups["ptm_type"][0]] = ptm_type > 0
        window_slots = torch.tensor(groups["window"], device=device)
        known_window = sequence_window != PAD_AA
        known_window[:, center] = False
        candidates[:, window_slots] = known_window
        candidates &= ~self.token_drop_mask.unsqueeze(0)  # never ask for an ablated token

        # Each available GROUP (domain, PTM type, window) is equally likely, then a uniform
        # position inside the window: a plain uniform choice over the 20 window slots + 2
        # categorical ones would ask for an amino acid ~90% of the time, the easiest target
        # to recover from the ESM embedding alone. A sample is masked with prob mlm_prob.
        weights = candidates.float()
        weights[:, window_slots] /= weights[:, window_slots].sum(dim=1, keepdim=True).clamp(min=1.0)
        has_candidate = candidates.any(dim=1)
        weights[~has_candidate, 0] = 1.0  # placeholder row for multinomial, deselected below
        slot = torch.multinomial(weights, 1).squeeze(1)
        selected = has_candidate & (torch.rand(B, device=device) < self.mlm_prob)
        slot = torch.where(selected, slot, torch.full_like(slot, -1))

        # Target in the shared label space: categorical vocabulary, then amino acids
        window_pos = (slot - groups["window"][0]).clamp(0, self.window_size - 1)
        aa_target = self._total_vocab_size + sequence_window.gather(1, window_pos.unsqueeze(1)).squeeze(1)
        target = torch.where(slot == groups["domain"][0], domain_label, aa_target)
        target = torch.where(slot == groups["ptm_type"][0], ptm_type, target)
        target = torch.where(selected, target, torch.full_like(target, MLM_IGNORE_INDEX))
        return slot, target

    def forward(
        self,
        esm_repr,
        ptm_type,
        loc_label,
        domain_label,
        wt_aa,
        mut_aa,
        distance_to_ptm,
        sequence_window,
        wt_features_3d,
        ptm_graph_features,
        graph=None,
    ):
        batch_size = esm_repr.size(0)

        # Global feature projections
        proj_esm = self.esm_projection((esm_repr.float() - self.esm_mean) / self.esm_std)
        proj_dist = self.dist_projection(self.encode_ptm_distances(distance_to_ptm, ptm_graph_features))

        proj_dist = nn.functional.layer_norm(proj_dist, [self.d_model])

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
        x3d, missing_3d = self.encode_3d_features(wt_features_3d)
        feat_wt = torch.cat([raw_emb_wt, phys_wt, x3d, missing_3d], dim=-1)  # d_model + 3 + 4 + 4 = d_model + 11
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
                emb_wt,
                emb_mut,
                emb_meta,
                emb_seq_window,
            ],
            dim=1,
        )

        if bert_input.size(1) != self.num_tokens:
            raise ValueError(f"Expected {self.num_tokens} input tokens (window_size={self.num_tokens - 8}), got {bert_input.size(1)}")

        # MLM objective of the free neurons: only while training (evaluation and inference
        # always see the full, unmasked input)
        mlm_slot = mlm_target = None
        if self.mlm_head is not None and self.training and self.mlm_prob > 0:
            mlm_slot, mlm_target = self.sample_mlm_targets(domain_label, ptm_type, sequence_window)
            masked = F.one_hot(mlm_slot.clamp(min=0), self.num_tokens).bool() & (mlm_slot >= 0).unsqueeze(1)
            bert_input = torch.where(masked.unsqueeze(-1), self.mask_token.expand_as(bert_input), bert_input)
            # A masked window residue is also hidden in the residue graph, where the node at
            # the same sequence offset would otherwise give its amino acid away
            if graph is not None and self.graph_encoder is not None:
                offset = mlm_slot - token_group_indices(self.window_size)["window"][0] - self.window_size // 2
                is_window = mlm_slot >= token_group_indices(self.window_size)["window"][0]
                node_offset = graph["seq_off"].long() - self.graph_encoder.offset_clip
                hide = is_window.unsqueeze(1) & (node_offset == offset.unsqueeze(1))
                graph = {**graph, "aa": torch.where(hide, torch.full_like(graph["aa"], PAD_AA), graph["aa"])}

        bert_input = bert_input + self.slot_embedding

        # True = ignore as key: dropped token groups (ablations) and, below, graph padding
        padding_mask = self.token_drop_mask.unsqueeze(0).expand(batch_size, -1)
        if self.graph_encoder is not None:
            if graph is None:
                raise ValueError("This SenseBERT was built with use_graph=True: pass the residue graph "
                                 "(MutationEffectDataset with a graph_store)")
            graph_tokens = self.graph_encoder(graph, self.aa_embedding, self.aa_physical_features) + self.graph_token_type
            bert_input = torch.cat([bert_input, graph_tokens], dim=1)
            padding_mask = torch.cat([padding_mask, ~graph["node_mask"].bool()], dim=1)

        bert_output = self.bert_encoder(bert_input, src_key_padding_mask=padding_mask)
        bert_output = self.layer_norm(bert_output)

        cls_representation = bert_output[:, 0, :]
        cls_representation_reg = F.dropout(cls_representation, p=0.2, training=self.training)

        concepts = self.concept_layer(cls_representation_reg)

        # Split the concept space: a subset drives the pathogenicity head,
        # the rest ("free" neurons) only receives gradient via reconstruction
        # (and the batch-level penalties in utils.loss_fn).
        binary_concepts = self.binary_concept_norm(concepts[:, :self.binary_concept_dim])
        free_concepts = concepts[:, self.binary_concept_dim:]
        if self.free_concept_norm is not None:
            free_concepts = self.free_concept_norm(free_concepts)
        stable_concepts = torch.cat([binary_concepts, free_concepts], dim=1)

        logits = self.output_layer(binary_concepts)

        if self.reconstruction_head is not None:
            recon_pred = self.reconstruction_head(free_concepts)
            # NaN (no valid structure) is preserved here on purpose: utils.loss_fn masks
            # it per element, so unknown values send no gradient through reconstruction.
            raw_recon_target = wt_features_3d
            recon_target = (raw_recon_target - self.recon_mean) / self.recon_std
        elif mlm_target is not None:
            # Classification instead of regression: recon_target is then a LongTensor of
            # class indices (MLM_IGNORE_INDEX = nothing masked), utils.loss_fn tells them apart
            slot_onehot = F.one_hot(mlm_slot.clamp(min=0), self.num_tokens).float()
            recon_pred = self.mlm_head(torch.cat([free_concepts, slot_onehot], dim=1))
            recon_target = mlm_target
        else:
            recon_pred, recon_target = None, None

        # The NORMALIZED concepts are returned: they are what the heads actually use,
        # so they are what loss_fn's penalties, the explainability trees and the
        # exported concept vectors (vector_conceptos) must look at.
        return logits, stable_concepts, recon_pred, recon_target

def load_basic(eval_mode: bool = True) -> SenseBERT:
    """Instancia y devuelve SenseBERT listo para pruebas/inferencia sin requerir argumentos."""
    # 1. Asegurar dependencias globales mínimas si no existen en el scope
    if "PHYSICAL_PROPERTIES" not in globals():
        # [Molecular Weight, Net Charge, Solvent Accessibility] para 20 aminoácidos canónicos
        globals()["PHYSICAL_PROPERTIES"] = [
            [float(np.random.uniform(75, 204)), float(np.random.choice([-1, 0, 1])), float(np.random.uniform(0.1, 1.0))]
            for _ in range(20)
        ]

    if "get_blosum62_tensor" not in globals():
        globals()["get_blosum62_tensor"] = lambda: torch.eye(21, 21)

    # 2. Configuración dummy estándar:
    # - esm_dim = 1280 (ESM-1v / ESM-2 650M)
    # - total_vocab_size = 1000 (suficiente para loc_label, domain_label y ptm_type combinados)
    model = SenseBERT(
        esm_dim=1280,
        total_vocab_size=1000,
        num_amino_acids=21,
        d_model=64,
        nhead=4,
        num_layers=3,
        use_blosum_init=False,
        concept_dim=12,
        binary_concept_dim=5,
        recon_mean=torch.zeros(4),
        recon_std=torch.ones(4),
    )

    if eval_mode:
        model.eval()

    return model


# =============================================================================
# SenseBERT V1 (TFG beta): no residue graph, no 3D features, no free concept neurons.
# Same token-level design as the original model_v2.py of the tfg_juan_diaz repo
# ([CLS], ESM, PTM distance, ESM score, WT, MUT, localization, domain, PTM type,
# sequence window -> Transformer encoder -> 5 concept neurons -> binary head), with the
# input-handling problems of that version fixed:
#   - every numeric input (ESM embedding, ESM score, PTM distance) is standardized with
#     statistics of the TRAIN split only, stored as buffers so they travel with the
#     checkpoint (the TFG standardized the ESM score over the whole dataset, test included);
#   - the PTM distance is log1p-scaled with "no PTM" (inf) and "unknown" (NaN) flags,
#     instead of the 999 sentinel fed raw to a Linear layer;
#   - a learned slot embedding per fixed token (optional, on by default): the encoder is
#     permutation-invariant, so without it the window lost its order and the MUT token
#     was indistinguishable from a window residue of the same amino acid;
#   - the NORMALIZED concepts are returned (what the head uses), so the decorrelation
#     penalty cannot be satisfied by shrinking them.
# =============================================================================

def v1_vocab_sizes():
    """(num_loc, num_dom, num_ptm, total_vocab_size) of the shared categorical embedding,
    with the fixed constants.py vocabularies ("Unknown" = index 0, shared)."""
    sizes = [sum(1 for w in vocab if w != "Unknown") for vocab in (VOCAB_LOCALIZATION, VOCAB_DOMAIN, VOCAB_PTM)]
    return (*sizes, 1 + sum(sizes))


def numeric_array(series):
    """Float array of a column; None -> NaN, inf kept."""
    return np.asarray([np.nan if v is None else float(v) for v in series], dtype=np.float64)


class MutationEffectDatasetV1(torch.utils.data.Dataset):
    """Inputs of SenseBERT_v1 for the rows of a dataframe already passed through
    utils.encode_categorical_columns (loc_idx, domain_idx, ptm_idx, wt_idx, mut_idx).
    Numeric inputs are kept RAW (esm_score_raw; PTM distance with inf = no PTM and
    NaN = unknown): SenseBERT_v1 standardizes them with its train-split buffers."""

    def __init__(self, part_df):
        num_loc, num_dom, _, _ = v1_vocab_sizes()
        self.esm_reprs = torch.tensor(np.stack(part_df["esm_embedding"].to_numpy()).astype(np.float32))
        self.esm_scores = torch.tensor(numeric_array(part_df["esm_score_raw"]), dtype=torch.float32)
        self.distance_to_ptm = torch.tensor(numeric_array(part_df["Distance_to_Nearest_PTM"]), dtype=torch.float32)
        # Global indices in the shared embedding: 0 = Unknown, then the localization,
        # domain and PTM-type classes one after the other
        loc = part_df["loc_idx"].to_numpy()
        dom = part_df["domain_idx"].to_numpy()
        ptm = part_df["ptm_idx"].to_numpy()
        self.loc_labels = torch.tensor(loc).long()
        self.domain_labels = torch.tensor(np.where(dom > 0, dom + num_loc, 0)).long()
        self.ptm_type_idx = torch.tensor(np.where(ptm > 0, ptm + num_loc + num_dom, 0)).long()
        self.wt_amino_acid = torch.tensor(part_df["wt_idx"].to_numpy()).long()
        self.mut_amino_acid = torch.tensor(part_df["mut_idx"].to_numpy()).long()
        self.sequence_windows = torch.tensor(
            [[AA_TO_IDX.get(aa, 20) for aa in seq] for seq in part_df["Sequence_Window"]]
        ).long()
        self.effect_labels = torch.tensor(part_df["Effect"].to_numpy(dtype=np.float32))

    def __len__(self):
        return len(self.effect_labels)

    def __getitem__(self, idx):
        return {
            "esm_repr": self.esm_reprs[idx],
            "esm_score": self.esm_scores[idx],
            "distance_to_ptm": self.distance_to_ptm[idx],
            "ptm_type": self.ptm_type_idx[idx],
            "loc_label": self.loc_labels[idx],
            "domain_label": self.domain_labels[idx],
            "wt_aa": self.wt_amino_acid[idx],
            "mut_aa": self.mut_amino_acid[idx],
            "sequence_window": self.sequence_windows[idx],
            "effect_label": self.effect_labels[idx],
        }


def build_loader_v1(part_df, shuffle, batch_size=128):
    """DataLoader of SenseBERT_v1 over the rows of `part_df` (see MutationEffectDatasetV1).
    Only the training loader should be shuffled."""
    return torch.utils.data.DataLoader(MutationEffectDatasetV1(part_df), batch_size=batch_size,
                                       shuffle=shuffle, num_workers=0, pin_memory=True)


def v1_input_stats(train_df, eps=1e-6):
    """Standardization statistics of SenseBERT_v1's numeric inputs, from the TRAIN split
    only (pass them to the constructor): per-dimension ESM embedding mean/std, raw ESM
    score mean/std and log1p PTM-distance mean/std over the finite (real) distances."""
    esm = np.stack(train_df["esm_embedding"].to_numpy()).astype(np.float64)
    score = numeric_array(train_df["esm_score_raw"])
    dist = numeric_array(train_df["Distance_to_Nearest_PTM"])
    dist = np.log1p(np.clip(dist[np.isfinite(dist)], 0, None))
    return {
        "esm_mean": torch.tensor(esm.mean(0), dtype=torch.float32),
        "esm_std": torch.tensor(np.maximum(esm.std(0), eps), dtype=torch.float32),
        "score_mean": float(np.nanmean(score)),
        "score_std": float(max(np.nanstd(score), eps)),
        "dist_mean": float(dist.mean()) if dist.size else 0.0,
        "dist_std": float(max(dist.std(), eps)) if dist.size else 1.0,
    }


class SenseBERT_v1(nn.Module):
    """SenseBERT V1: Transformer encoder over [CLS, ESM, PTM distance, ESM score, WT, MUT,
    localization, domain, PTM type, window_1..window_N] tokens, 5 concept neurons and a
    linear binary head. forward() returns (logits [B, 1], normalized concepts [B, 5])."""

    NUM_FIXED_TOKENS = 9  # CLS, ESM, distance, score, WT, MUT, loc, domain, PTM type

    def __init__(self, esm_dim, total_vocab_size, window_size, num_amino_acids=21, d_model=64, nhead=4,
                 num_layers=3, concept_dim=5, dropout=0.2, slot_embedding=True,
                 esm_mean=None, esm_std=None, score_mean=0.0, score_std=1.0, dist_mean=0.0, dist_std=1.0):
        super().__init__()
        self.d_model = d_model
        self._esm_dim = esm_dim
        self._total_vocab_size = total_vocab_size
        self.window_size = window_size
        self.num_tokens = self.NUM_FIXED_TOKENS + window_size

        # Train-split standardization statistics (v1_input_stats), saved with the weights
        self.register_buffer("esm_mean", torch.zeros(esm_dim) if esm_mean is None else torch.as_tensor(esm_mean).float())
        self.register_buffer("esm_std", torch.ones(esm_dim) if esm_std is None else torch.as_tensor(esm_std).float())
        self.register_buffer("score_stats", torch.tensor([score_mean, score_std], dtype=torch.float32))
        self.register_buffer("dist_stats", torch.tensor([dist_mean, dist_std], dtype=torch.float32))

        self.global_tokenizer = nn.Embedding(total_vocab_size, d_model)
        self.aa_embedding = nn.Embedding(num_amino_acids, d_model)
        self.esm_projection = nn.Sequential(nn.Linear(esm_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        # [standardized log1p distance, "no PTM" flag, "unknown" flag]
        self.dist_projection = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.score_projection = nn.Sequential(nn.Linear(1, d_model), nn.GELU(), nn.LayerNorm(d_model))

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        if slot_embedding:
            self.slot_embedding = nn.Parameter(torch.zeros(1, self.num_tokens, d_model))
            nn.init.normal_(self.slot_embedding, std=0.02)
        else:
            self.slot_embedding = None

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
                                                   dropout=dropout, activation="gelu", batch_first=True)
        self.bert_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = dropout

        self.concept_layer = nn.Linear(d_model, concept_dim)
        self.concept_norm = nn.LayerNorm(concept_dim)
        self.output_layer = nn.Linear(concept_dim, 1)

    def esm_dim(self):
        return self._esm_dim

    def total_vocab_size(self):
        return self._total_vocab_size

    def encode_distance(self, distance_to_ptm):
        """[B] raw distances -> [B, 3]: standardized log1p value (0 when not real),
        "no PTM" flag (inf) and "unknown" flag (NaN)."""
        d = distance_to_ptm.float()
        real = torch.isfinite(d)
        value = torch.log1p(torch.where(real, d.clamp(min=0), torch.zeros_like(d)))
        value = (value - self.dist_stats[0]) / self.dist_stats[1]
        value = torch.where(real, value, torch.zeros_like(value))
        return torch.stack([value, torch.isinf(d).float(), torch.isnan(d).float()], dim=1)

    def forward(self, esm_repr, esm_score, ptm_type, loc_label, domain_label, wt_aa, mut_aa, distance_to_ptm,
                sequence_window):
        batch_size = esm_repr.size(0)
        proj_esm = self.esm_projection((esm_repr.float() - self.esm_mean) / self.esm_std)
        score = ((esm_score.float() - self.score_stats[0]) / self.score_stats[1]).nan_to_num(0.0)
        proj_score = self.score_projection(score.unsqueeze(1))
        proj_dist = self.dist_projection(self.encode_distance(distance_to_ptm))

        emb_meta = self.global_tokenizer(torch.stack([loc_label, domain_label, ptm_type], dim=1))
        bert_input = torch.cat([
            self.cls_token.expand(batch_size, -1, -1),
            proj_esm.unsqueeze(1), proj_dist.unsqueeze(1), proj_score.unsqueeze(1),
            self.aa_embedding(wt_aa).unsqueeze(1), self.aa_embedding(mut_aa).unsqueeze(1),
            emb_meta, self.aa_embedding(sequence_window),
        ], dim=1)
        if bert_input.size(1) != self.num_tokens:
            raise ValueError(f"Expected {self.num_tokens} tokens (window_size={self.window_size}), got {bert_input.size(1)}")
        if self.slot_embedding is not None:
            bert_input = bert_input + self.slot_embedding

        cls = self.layer_norm(self.bert_encoder(bert_input))[:, 0, :]
        cls = F.dropout(cls, p=self.dropout, training=self.training)
        concepts = self.concept_norm(self.concept_layer(cls))
        return self.output_layer(concepts), concepts


def load_sensebert_v1(path, device="cpu"):
    """(model in eval mode, checkpoint dict) from a scripts/train_v1.py checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = SenseBERT_v1(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint