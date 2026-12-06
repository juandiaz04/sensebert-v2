#!/usr/bin/env python3
"""
utils.py
===========================================================================
Script containing utility functions needed for training, evaluation and inference of the SenseBERT model.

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
from tqdm import tqdm
from sensebert.model import MutationEffectDataset, SenseBERT, MLM_IGNORE_INDEX
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit, StratifiedGroupKFold
import numpy as np
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from sensebert.constants import AA_TO_IDX, VOCAB_DOMAIN, VOCAB_PTM, VOCAB_LOCALIZATION, PROTEINS_OF_INTEREST
from sensebert.protein_graph import compute_graph_3d_stats

# Order matches MutationEffectDataset.wt_features_3d and SenseBERT's recon target
STRUCTURE_3D_COLS = ['closeness_3d', 'betweenness_3d', 'salt_bridge_3d', 'is_interface_3d']
PTM_DISTANCE_COLS = ['Distance_to_Nearest_PTM', 'ptm_graph_dist_min', 'ptm_graph_count_radius', 'ptm_graph_density']
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score
from scipy.stats import spearmanr
import os
import glob
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from bioservices import UniProt
import requests
from sensebert import http_cache

def batch_variance_regularization(concepts, target_std=0.5, eps=1e-4):
    """VICReg-style variance term: penalizes every concept neuron whose standard
    deviation ACROSS THE BATCH falls below `target_std`, i.e. neurons that give (almost)
    the same value for every mutation and therefore carry no information. Together with
    the covariance (orthogonality) penalty in loss_fn, this keeps the concept space from
    collapsing onto a single dominant axis (typically "how pathogenic") or onto constants.
    Replaces the former batch-entropy term, whose optimum (a uniform softmax over the
    batch) was exactly a constant neuron -- harmless only while the penalties were
    computed on un-normalized concepts and could be dodged by shrinking their scale.
    Expects the NORMALIZED concepts returned by SenseBERT.forward: each group (binary /
    free) is LayerNorm-ed per sample to variance 1, so a neuron's batch std is at most
    ~1 on average and `target_std` is a fraction of that ceiling.
    Args:
    concepts (torch.Tensor): Batch of normalized concept activations, shape [batch_size, num_concepts].
    target_std (float): Minimum batch std each neuron should keep (default: 0.5).
    Returns:
    torch.Tensor: Scalar >= 0; 0 when every neuron's batch std is at least `target_std`.
    """
    if concepts.shape[0] <= 1:
        return torch.zeros((), device=concepts.device)
    std = torch.sqrt(concepts.var(dim=0) + eps)
    return F.relu(target_std - std).mean()


def loss_fn(outputs, targets, probs, concepts, criterion, device, epoch=0,
            recon_pred=None, recon_target=None,
            variance_weight=0.1, variance_warmup_epochs=10, recon_weight=0.05):
    """Custom loss function created due to the specific requirements of our dataset.
    The base loss is a BCEWithLogitsLoss, which is calibrated with the following penalties:
    1. (Removed) Doubtful predictions penalty: it pushed probabilities away from 0.5 and distorted their calibration.
    2. Concept correlation penalty: Calculates the covariance matrix of the learned concepts in the batch and penalizes cross-correlations (off-diagonal) to encourage each neuron to learn something different and avoid redundant concepts.
    3. Batch variance penalty (VICReg-style): Discourages the concept space from collapsing by penalizing neurons whose value barely changes across the batch. Its weight is annealed in linearly over `variance_warmup_epochs` so it does not fight early learning of the primary binary task.
    Penalties 2 and 3 are computed on the NORMALIZED concepts returned by SenseBERT.forward, so they cannot be satisfied by just shrinking the activations.
    4. Objective of the "free" concept neurons (optional, only active if recon_pred/recon_target are provided), since they receive no gradient from the binary head otherwise: MSE against the structural features (free_objective="recon", float targets) or cross-entropy on the masked context token (free_objective="mlm", integer targets). Both are weighted by `recon_weight`.
    This is necessary because the dimensionality of ESM is much larger than that of the other features, and those embeddings already represent very powerful predictions by themselves. We want the model to attend to the other features to refine those predictions.
    """

    # If for any reason a NaN residue enters the model, we stop it dead in its tracks
    if torch.isnan(outputs).any() or torch.isnan(concepts).any():
        outputs = torch.nan_to_num(outputs, nan=0.0)
        concepts = torch.nan_to_num(concepts, nan=0.0)
        probs = torch.sigmoid(outputs)
    loss_base = criterion(outputs, targets)

    # (The former "doubtful predictions" penalty, which pushed probabilities away from 0.5,
    # was removed: it distorted the calibration of the output probabilities.)

    # Penalize the lack of orthogonality between concepts to encourage each neuron to learn something different
    centered_concepts = concepts - concepts.mean(dim=0, keepdim=True)

    # Calculate the covariance/correlation matrix of the batch [3, 3]
    # This must be done on the normalized matrix so it does not blow up
    fact = 1.0 / (concepts.shape[0] - 1) if concepts.shape[0] > 1 else 1.0
    cov_matrix = fact * centered_concepts.t().matmul(centered_concepts)

    identity = torch.eye(concepts.shape[1], device=device)

    # Penalize off-diagonal values (high correlation between concepts)
    error_matrix = cov_matrix - identity * torch.diag(cov_matrix)
    loss_orthogonality = torch.mean(error_matrix ** 2)

    # Batch variance (anti-collapse) penalty, annealed in over the first epochs
    loss_variance = batch_variance_regularization(concepts)
    variance_anneal = min(1.0, epoch / max(variance_warmup_epochs, 1))
    effective_variance_weight = variance_weight * variance_anneal

    total_loss = loss_base + 0.3 * loss_orthogonality + effective_variance_weight * loss_variance

    # Reconstruction penalty for the "free" concept neurons introduced alongside the entropy term.
    # recon_target can contain NaN, and DIFFERENT target dimensions can have very
    # different coverage (e.g. FoldX's stability terms are populated for every scanned
    # mutation, but foldx_ddg_binding is only populated for the subset with a real
    # deposited complex -- currently 0 rows while --include-binding is off). Masking
    # per ROW (dropping a row if ANY dimension is NaN) would zero out the entire term
    # whenever just one sparsely-covered dimension is NaN, discarding the real signal
    # from the well-covered dimensions too. Mask per ELEMENT instead: each dimension
    # trains on whichever rows actually have a value for THAT dimension, independent of
    # the others. Rows/dimensions excluded here still fully participate in loss_base,
    # loss_orthogonality and loss_variance above -- this is not a
    # row-level dropna.
    if recon_pred is not None and recon_target is not None and not torch.is_floating_point(recon_target):
        # MLM objective (SenseBERT(free_objective="mlm")): class indices of the masked
        # tokens, MLM_IGNORE_INDEX for the samples where nothing was masked
        if (recon_target != MLM_IGNORE_INDEX).any():
            loss_mlm = F.cross_entropy(recon_pred, recon_target, ignore_index=MLM_IGNORE_INDEX)
            total_loss = total_loss + recon_weight * loss_mlm
    elif recon_pred is not None and recon_target is not None:
        valid_mask = ~torch.isnan(recon_target)
        if valid_mask.any():
            loss_recon = F.mse_loss(recon_pred[valid_mask], recon_target[valid_mask])
            total_loss = total_loss + recon_weight * loss_recon
        # else: no element in this batch has a real reconstruction target -- skip the
        # term entirely rather than computing MSE over an empty tensor.

    return total_loss

def batch_graph_to_device(batch, device):
    """The batched residue graph (dict of tensors) on `device`, or None if the dataset
    has no graph store (model built with use_graph=False)."""
    if 'graph' not in batch:
        return None
    return {k: v.to(device) for k, v in batch['graph'].items()}


def graph_dataset_kwargs(df, graph_store):
    """Extra MutationEffectDataset arguments for the residue graph ({} without a store)."""
    if graph_store is None:
        return {}
    return dict(graph_store=graph_store, protein_ids=df['Protein_ID'].tolist(),
                residue_positions=df['Residue_Position'].tolist())


def graph_3d_stats_for(train_loader, graph_store):
    """Graph node 3D standardization stats from the TRAIN proteins only (None, None without a store)."""
    if graph_store is None:
        return None, None
    mean, std = compute_graph_3d_stats(graph_store, set(train_loader.dataset.protein_ids))
    return torch.tensor(mean), torch.tensor(std)


# Model evaluation function
def evaluate_model(model, test_loader, criterion, device, epoch=0, threshold=0.5):
    """Calculates the accuracy and loss of the model on the test set.

    Puts the model in evaluation mode, iterates over the test set without calculating gradients, and accumulates true labels, predictions, probabilities, and loss to calculate final metrics.

    Args:
        threshold (float): The threshold to convert probabilities into binary predictions.

    Returns:
        tot_labels (list): List of true labels.
        tot_predic (list): List of model predictions.
        avg_val_loss (float): Average classification loss (criterion = BCE only, WITHOUT the
            regularization penalties) over the loader. train() selects the checkpoint on
            AUPRC from tot_probs instead; BCE and the full loss_fn value are for monitoring.
        tot_probs (list): List of predicted probabilities by the model.

    Raises:
        ZeroDivisionError: If the size of the test set is zero, handled during average loss calculation.
    """
    tot_labels = []
    tot_predic = []
    tot_probs = []
    tot_concepts = []
    total_val_loss = 0.0
    total_bce = 0.0

    model.eval() # Evaluation mode

    with torch.no_grad(): 
        test_correct = 0
        test_total = 0
        pbar = tqdm(test_loader, leave=False)
        pbar.set_description("Evaluating")
        
        for batch in pbar:
            # Move all data to be used for training to CUDA
            esm_repr = batch['esm_repr'].to(device)
            ptm_type = batch['ptm_type'].to(device)
            loc = batch['loc_label'].to(device)
            dom = batch['domain_label'].to(device)
            wt = batch['wt_aa'].to(device)
            mut = batch['mut_aa'].to(device)
            dist = batch['distance_to_ptm'].to(device)
            features = batch['wt_features_3d'].to(device)
            ptm_graph = batch['ptm_graph_features'].to(device)
            #phenotype = batch['phenotype_label'].to(device)

            sequence_window = batch['sequence_window'].to(device)
            graph = batch_graph_to_device(batch, device)
            # Labels as float for BCELoss and shape [Batch, 1]
            targets = batch['effect_label'].to(device).float().unsqueeze(1)

            # Forward pass, collect the output of the concept neurons to generate explainability trees
            # NOTE: esm_score is deliberately not passed to the model (see model.py) --
            # it stays available in `batch` for diagnostics elsewhere, just unused here.
            test_output, concepts, recon_pred, recon_target = model(
                esm_repr, ptm_type, loc, dom, wt, mut, dist, sequence_window, features, ptm_graph, graph=graph
            )

            # Obtain probability and most likely class
            probs = torch.sigmoid(test_output)
            predicts = (probs > threshold).float()

            # Full loss (BCE + concept orthogonality + batch variance + reconstruction), for
            # monitoring, and the BCE alone (checkpoint selection uses AUPRC, in train())
            loss = loss_fn(test_output, targets, probs, concepts, criterion, device, epoch,
                            recon_pred=recon_pred, recon_target=recon_target)
            test_correct += (predicts == targets).sum().item()
            test_total += targets.size(0)
            total_val_loss += loss.item()
            total_bce += criterion(test_output, targets).item()

            # Return accuracy and loss values
            acc = 100 * test_correct / test_total
            pbar.set_postfix(Accuracy=f"{acc:.2f}%", Loss=f"{loss.item():.4f}")
            
            # Save for final metrics (move to CPU)
            # reshape(-1), not squeeze(): with a 1-element batch squeeze() gives a 0-d
            # array whose .tolist() is a bare float, and extend() then raises TypeError
            tot_labels.extend(targets.cpu().reshape(-1).numpy().tolist())
            tot_predic.extend(predicts.cpu().reshape(-1).numpy().tolist())
            tot_probs.extend(probs.cpu().reshape(-1).numpy().tolist())
            tot_concepts.extend(concepts.cpu().numpy().tolist())  # Also save concepts for later analysis

    # Print final F1 per class
    f1_per_class = f1_score(tot_labels, tot_predic, average=None) * 100
    f1_pathogenic = f1_per_class[1]
    f1_benign = f1_per_class[0]
    print(f"F1 Benign (Class 0): {f1_benign:.2f}% | F1 Pathogenic (Class 1): {f1_pathogenic:.2f}%")

    # Average loss calculation (as long as there are labels in the batch)
    n_batches = len(test_loader)
    avg_full_loss = total_val_loss / n_batches if n_batches else 0.0
    avg_val_loss = total_bce / n_batches if n_batches else 0.0
    print(f"BCE: {avg_val_loss:.4f} | Full loss (with penalties): {avg_full_loss:.4f}")

    return tot_labels, tot_predic, avg_val_loss, tot_probs, np.array(tot_concepts) if 'tot_concepts' in locals() else None


def compute_recon_stats(train_loader, eps=1e-6):
    """Computes mean/std for SenseBERT's reconstruction target, using ONLY the
    training fold's already-cleaned dataset tensors (never the test/validation
    split, to avoid leaking its distribution into training).
    Must be called after building train_loader (create_balanced_dataset /
    create_dataset_cross_validation) and before instantiating SenseBERT, so the
    resulting (mean, std) can be passed as recon_mean/recon_std to the model.
    NOTE: esm_score and distance_to_ptm are deliberately excluded from this target.
    esm_score in particular is itself a strong raw pathogenicity predictor, so
    reconstructing it re-encodes "how pathogenic" into the neurons meant to be free
    from that signal (measured empirically: 0.707 Spearman between the free-neuron
    PC1 and SenseBERT_score when esm_score was included, vs 0.885 for the full
    concept vector -- barely decorrelated). Only the 4 structural/context features
    are used now.
    Args:
    train_loader (DataLoader): Training DataLoader wrapping a MutationEffectDataset.
    Returns:
    mean (torch.Tensor): Shape [4], feature order [closeness_3d, betweenness_3d, salt_bridge_3d, is_interface_3d].
    std (torch.Tensor): Shape [4], same order, clamped away from 0 to avoid division blow-ups.
    """
    ds = train_loader.dataset
    feats = ds.wt_features_3d.t()  # stored as [4, N] -> [N, 4] (closeness, betweenness, salt_bridge, is_interface)
    # NaN = no valid structure for that residue: excluded from the statistics. A column
    # with no known value at all falls back to (0, 1), i.e. no standardization.
    mean = torch.nanmean(feats, dim=0)
    std = torch.sqrt(torch.nanmean((feats - mean) ** 2, dim=0))
    mean = torch.nan_to_num(mean, nan=0.0)
    std = torch.nan_to_num(std, nan=1.0)
    # A feature constant in train is left unscaled (std 1): these stats also standardize
    # the model INPUT (SenseBERT.encode_3d_features), where dividing by ~0 would blow up
    # any different value seen at inference
    std = torch.where(std < eps, torch.ones_like(std), std)
    return mean, std


def compute_input_stats(train_loader, eps=1e-6):
    """Standardization stats for SenseBERT's numeric inputs, from the TRAIN split only
    (same rule as compute_recon_stats; pass them to SenseBERT, which stores them as buffers):
      - esm_mean/esm_std [esm_dim]: per dimension of the raw ESM embedding;
      - ptm_dist_mean/ptm_dist_std [4]: of the log1p PTM-distance values, over real
        (finite) values only -- "no PTM" / unknown rows are flags, not values
        (SenseBERT.ptm_distance_values).
    A dimension constant in train is left unscaled (std 1)."""
    ds = train_loader.dataset
    esm = ds.esm_reprs.float()
    esm_mean = esm.mean(dim=0)
    esm_std = esm.std(dim=0, unbiased=False)
    esm_std = torch.where(esm_std < eps, torch.ones_like(esm_std), esm_std)

    values, real, _ = SenseBERT.ptm_distance_values(ds.distance_to_ptm, ds.ptm_graph_features)
    values = torch.where(real, values, torch.full_like(values, float("nan")))
    ptm_mean = torch.nan_to_num(torch.nanmean(values, dim=0), nan=0.0)
    ptm_std = torch.nan_to_num(torch.sqrt(torch.nanmean((values - ptm_mean) ** 2, dim=0)), nan=1.0)
    ptm_std = torch.where(ptm_std < eps, torch.ones_like(ptm_std), ptm_std)
    return dict(esm_mean=esm_mean, esm_std=esm_std, ptm_dist_mean=ptm_mean, ptm_dist_std=ptm_std)


def compute_esm_score_stats(reference_df):
    """Mean/std of esm_score_raw from the SAME corpus pickle create_dataset.py used to fit
    the StandardScaler for the training-time 'esm_score' column (create_dataset.py:786-787).
    That scaler is never persisted anywhere, so predict.py / predict_full_protein.py must
    replicate its exact mean/std to produce an esm_score on the same scale the training
    dataframe uses.
    NOTE: esm_score is no longer fed into SenseBERT's forward() (see model.py -- it was
    removed as a model input to test whether esm_repr alone is enough, without also
    injecting ESM's own derived WT->MUT comparison as a shortcut). This function still
    matters because esm_score is kept in MutationEffectDataset/the dataframe pipeline for
    diagnostics (explainability tree, PC1-vs-SenseBERT_score checks, benchmarking.ipynb),
    and those comparisons need it on a consistent, training-matched scale.
    Args:
    reference_df (pd.DataFrame): The full corpus pickle produced by create_dataset.py (must
    contain 'esm_score_raw'), i.e. the same file later fed into split.py / train.py.
    Returns:
    mean (float), std (float)
    """
    raw = pd.to_numeric(reference_df['esm_score_raw'], errors='coerce').dropna()
    if raw.empty:
        raise ValueError("reference_df['esm_score_raw'] has no valid numeric values to compute stats from.")
    # ddof=0 (population std) to exactly match sklearn.StandardScaler, which create_dataset.py
    # used and pandas' default ddof=1 (sample std) would NOT reproduce.
    std = float(raw.std(ddof=0))
    return float(raw.mean()), std if std > 1e-8 else 1.0


def clean_null_values(df):
    """Resolves the null-handling steps that must run before searching for a protein
    split or building DataLoaders. This is the single source of truth for it: train.py,
    cross_validate.py and split.py all call this before find_balanced_protein_split /
    create_balanced_dataset / create_dataset_cross_validation. It MATTERS for splitting
    specifically because GroupShuffleSplit/StratifiedGroupKFold permute whatever set of
    groups (proteins) they are actually given -- if one script drops different rows
    than another before splitting, the same random_state produces a different split.
    Args:
    df (pd.DataFrame): Raw dataset as loaded from the training pickle.
    Returns:
    pd.DataFrame: Cleaned copy (Nearest_PTM/Domain_Affected/Localization_Affected nulls
    set to "Unknown", Distance_to_Nearest_PTM coerced to numeric, remaining NaNs
    anywhere else in the DataFrame dropped).
    """
    df = df.copy()
    columnas_con_nulos = ['Nearest_PTM', 'Domain_Affected', 'Localization_Affected']
    df[columnas_con_nulos] = df[columnas_con_nulos].fillna("Unknown")
    df['Distance_to_Nearest_PTM'] = pd.to_numeric(df['Distance_to_Nearest_PTM'], errors='coerce')

    # Legacy pickles stored "no valid structure" as 0 in all 3D columns. A real
    # residue of the contact graph always has closeness > 0 (it is never isolated:
    # its sequence neighbours are ~3.8 A away), so closeness == betweenness == 0
    # unambiguously identifies those rows -> convert to NaN (= unknown).
    if 'closeness_3d' in df.columns and 'betweenness_3d' in df.columns:
        no_structure = (df['closeness_3d'] == 0) & (df['betweenness_3d'] == 0)
        df.loc[no_structure, [c for c in STRUCTURE_3D_COLS if c in df.columns]] = np.nan

    # Columns where NaN is a meaningful value ("unknown"), handled inside
    # SenseBERT.forward (imputation + indicator flags, masked reconstruction):
    #  - foldx_*: DELIBERATELY sparse (partial FoldX scan coverage, and
    #    foldx_ddg_binding is NaN for every row whenever --include-binding was off);
    #  - 3D structure columns: NaN = no valid structure for the residue;
    #  - PTM distances: NaN = unknown (inf = known "no PTM");
    #  - structure_source: NaN = the protein has no structure at all.
    # A blanket dropna() would otherwise drop every one of those rows -- for
    # structure_source, every variant of every structure-less protein, so the model
    # would never learn the "no structure" case that predict.py does meet.
    nan_allowed = set(STRUCTURE_3D_COLS) | set(PTM_DISTANCE_COLS) | {'structure_source'}
    required_cols = [c for c in df.columns if not c.startswith('foldx_') and c not in nan_allowed]
    df = df.dropna(subset=required_cols)
    return df


def ptm_graph_array(df):
    """[N, 3] array of [ptm_graph_dist_min, ptm_graph_count_radius, ptm_graph_density]
    (compute_feature_graph.py), passed through UNCHANGED: finite = real value,
    dist_min inf = known "no PTM reachable", NaN = unknown. SenseBERT.forward turns
    inf/NaN into indicator flags. Legacy pickles filled every non-match with the
    (999, 0, 0) sentinel, which cannot tell "no PTM" from "no structure" -- those
    rows are mapped to unknown (NaN); re-run the scan + merge to recover the distinction.
    """
    cols = ["ptm_graph_dist_min", "ptm_graph_count_radius", "ptm_graph_density"]
    # copy=True: with pandas copy-on-write (>= 3.0) to_numpy can return a read-only view
    arr = df[cols].to_numpy(dtype=float, copy=True)
    # Exactly 999 (a real hop distance is never that large); must not catch inf = "no PTM"
    legacy_sentinel = arr[:, 0] == 999
    arr[legacy_sentinel] = np.nan
    return arr


def ptm_distance_array(df):
    """Distance_to_Nearest_PTM passed through UNCHANGED (finite = residues to the nearest
    PTM, inf = protein without PTM sites, NaN = unknown); SenseBERT.forward turns inf/NaN
    into indicator flags. (The 999 sentinel was only ever applied in memory, never stored
    in the pickles, and long proteins can have real distances > 999 -- so no conversion.)"""
    return pd.to_numeric(df["Distance_to_Nearest_PTM"], errors="coerce").to_numpy(dtype=float)


def fetch_sequence_single(accession, attempts=4):
    """Canonical sequence of ONE accession from its UniProt entry (/uniprotkb/<acc>.json,
    the same URL create_dataset.py downloads, so it is usually already in the download
    cache). Retries transient failures (network, 429, 5xx) with exponential backoff.
    Returns the sequence, or None if UniProt has no such entry or keeps failing."""
    url = f"https://rest.uniprot.org/uniprotkb/{accession}.json"
    for attempt in range(attempts):
        try:
            r = http_cache.get(url, timeout=30)
            if r.status_code == 200:
                return r.json().get("sequence", {}).get("value") or None
            if r.status_code in (400, 404):
                return None  # definitive: no such entry
        except Exception:
            pass
        time.sleep(2 ** attempt)
    return None


def fetch_sequences_batch(protein_ids, batch_size=90, retry_batch_size=20, request_delay=0.2,
                          batch_attempts=3, single_workers=8):
    """Bulk-fetches canonical UniProt FASTA sequences for many accessions per request,
    instead of one request per protein (14k proteins one-by-one would mean 14k round
    trips). Uses UniProt's /uniprotkb/stream endpoint with an OR'd accession query.
    That endpoint intermittently answers HTTP 500 to perfectly valid batches, so:
      1. each batch is retried `batch_attempts` times with exponential backoff;
      2. a batch that keeps failing is split into chunks of `retry_batch_size`;
      3. every accession still missing is fetched ONE BY ONE from its entry
         (fetch_sequence_single, `single_workers` in parallel), which is the endpoint
         create_dataset.py already used, hence mostly a disk-cache hit.
    Args:
    protein_ids (iterable): UniProt accessions (isoform suffixes like '-2' are stripped).
    batch_size (int): Accessions per request (default: 90 -- large OR queries can exceed
    UniProt's URL-length/query-complexity limits and get rejected outright).
    retry_batch_size (int): Chunk size for the retry of a failed batch (default: 20).
    request_delay (float): Seconds to sleep between requests, to avoid hammering the API.
    batch_attempts (int): Attempts per batch / chunk before giving up on it (default: 3).
    single_workers (int): Parallel workers for the one-by-one fallback (default: 8).
    Returns:
    dict: {accession: sequence}. Accessions UniProt has no entry for (retired, typo,
    non-UniProt identifier) are absent -- the caller decides how to handle them.
    """
    def parse_fasta(text, into):
        for record in text.split(">")[1:]:
            lines = record.splitlines()
            header, seq_lines = lines[0], lines[1:]
            # Header format: 'sp|P23945|FSHR_HUMAN ...' or 'tr|A0A...|...'
            accession = header.split("|")[1] if "|" in header else header.split()[0]
            into[accession] = "".join(seq_lines)

    def fetch_chunk(chunk):
        """True if the chunk was fetched (sequences added), False after every attempt failed."""
        query = " OR ".join(f"accession:{pid}" for pid in chunk)
        url = f"https://rest.uniprot.org/uniprotkb/stream?query={query}&format=fasta"
        for attempt in range(batch_attempts):
            try:
                r = http_cache.get(url, timeout=60)
                if r.status_code == 200:
                    parse_fasta(r.text, sequences)
                    return True
                if r.status_code not in (429, 500, 502, 503, 504):
                    return False  # not transient: retrying the same query is useless
            except Exception:
                pass
            time.sleep(2 ** attempt)
        return False

    clean_ids = sorted({str(p).split('-')[0].strip() for p in protein_ids})
    sequences = {}
    n_batches = -(-len(clean_ids) // batch_size)
    failed_batches = 0

    for bi, i in enumerate(range(0, len(clean_ids), batch_size), 1):
        chunk = clean_ids[i:i + batch_size]
        if not fetch_chunk(chunk):
            failed_batches += 1
            for j in range(0, len(chunk), retry_batch_size):
                fetch_chunk(chunk[j:j + retry_batch_size])
                time.sleep(request_delay)
        if bi % 10 == 0 or bi == n_batches:
            print(f"  Fetched sequences: {len(sequences)} / {len(clean_ids)} so far (batch {bi}/{n_batches}, "
                  f"{failed_batches} batch(es) needed a retry)...")
        time.sleep(request_delay)

    missing = [pid for pid in clean_ids if pid not in sequences]
    if missing:
        print(f"  {len(missing)} accession(s) still missing after the batch requests -- fetching them one by one...")
        with ThreadPoolExecutor(max_workers=single_workers) as executor:
            for pid, seq in zip(missing, executor.map(fetch_sequence_single, missing)):
                if seq:
                    sequences[pid] = seq
        still = [pid for pid in missing if pid not in sequences]
        print(f"  One-by-one fallback recovered {len(missing) - len(still)} / {len(missing)}"
              + (f"; no sequence for: {still[:10]}{'...' if len(still) > 10 else ''}" if still else ""))
    return sequences


def run_mmseqs_clustering(sequences, work_dir, min_seq_id=0.3, coverage=0.8, mmseqs_bin="mmseqs"):
    """Runs `mmseqs easy-linclust` ONCE on the given sequences and returns a
    {protein_id: cluster_representative_id} mapping. easy-linclust (linear-time) is
    used instead of the full easy-cluster/search workflow specifically because it is
    dramatically faster at this scale while still being adequate for "keep near-
    duplicate/homologous proteins out of both train and test" -- we don't need
    optimal clusters, just good-enough redundancy removal.
    Args:
    sequences (dict): {protein_id: amino_acid_sequence}.
    work_dir (Path): Scratch directory for MMseqs2's FASTA/DB/output files.
    min_seq_id (float): Minimum sequence identity (0-1) to consider two proteins
    homologous enough to force into the same split (default: 0.3, the standard
    "unrelated" cutoff used in protein ML benchmarks).
    coverage (float): MMseqs2 --min-seq-id pairing coverage threshold (default: 0.8).
    mmseqs_bin (str): Path to (or name of, if on PATH) the mmseqs executable.
    Returns:
    dict: {protein_id: cluster_representative_id}, covering every key in `sequences`.
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    fasta_path = work_dir / "sequences.fasta"
    with open(fasta_path, "w") as f:
        for pid, seq in sequences.items():
            f.write(f">{pid}\n{seq}\n")

    out_prefix = work_dir / "clusters"
    tmp_dir = work_dir / "mmseqs_tmp"
    cmd = [
        mmseqs_bin, "easy-linclust", str(fasta_path), str(out_prefix), str(tmp_dir),
        "--min-seq-id", str(min_seq_id), "-c", str(coverage), "--cov-mode", "0",
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    cluster_tsv = Path(f"{out_prefix}_cluster.tsv")
    cluster_map = {}
    with open(cluster_tsv) as f:
        for line in f:
            rep, member = line.rstrip("\n").split("\t")
            cluster_map[member] = rep

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return cluster_map


def compute_protein_clusters(df, protein_col="Protein_ID", min_seq_id=0.3, work_dir="mmseqs_work",
                              mmseqs_bin="mmseqs", cache_path=None):
    """Computes a homology-aware Cluster_ID for every unique protein in df[protein_col],
    via MMseqs2 easy-linclust on their canonical UniProt sequences. Call this ONCE --
    clustering doesn't depend on which random split seed is being evaluated, so calling
    it from inside find_balanced_protein_split's seed-search loop (500 iterations by
    default) would needlessly redo the exact same clustering hundreds of times.
    Args:
    df (pd.DataFrame): Must contain `protein_col`.
    protein_col (str): Column with UniProt accessions (default: 'Protein_ID').
    min_seq_id (float): Sequence identity threshold, 0-1 (default: 0.3).
    work_dir (str): Scratch directory for MMseqs2 files.
    mmseqs_bin (str): Path to the mmseqs executable.
    cache_path (str): If given, loads the mapping from here if it already exists AND
    covers every protein in df, and writes it there after computing -- avoids
    re-running MMseqs2 on repeated invocations, and keeps the clusters (hence the
    split) identical across train.py/valid_binary.py/split.py/cross_validate.py runs
    even if a later UniProt sequence fetch would partially fail.
    Returns:
    dict: {protein_id: cluster_representative_id}. Proteins whose sequence couldn't
    be fetched from UniProt map to themselves (their own singleton cluster), so they
    are not silently dropped from the split.
    """
    unique_ids = df[protein_col].unique().tolist()

    if cache_path and Path(cache_path).exists():
        cached = pd.read_csv(cache_path)
        cached_map = dict(zip(cached[protein_col], cached["Cluster_ID"]))
        missing = [pid for pid in unique_ids if pid not in cached_map]
        if not missing:
            print(f"Loading cached protein clusters from {cache_path}")
            return cached_map
        print(f"Cached clusters in {cache_path} miss {len(missing)} protein(s) of this dataset -- recomputing.")

    print(f"🔍 Fetching sequences for {len(unique_ids)} unique proteins...")
    sequences = fetch_sequences_batch(unique_ids)
    print(f"Got {len(sequences)} / {len(unique_ids)} sequences from UniProt")

    print(f"Running MMseqs2 easy-linclust once (min_seq_id={min_seq_id})...")
    cluster_map = run_mmseqs_clustering(sequences, work_dir, min_seq_id=min_seq_id, mmseqs_bin=mmseqs_bin)

    # Proteins whose sequence we couldn't fetch keep their own identity as a
    # singleton cluster, rather than being dropped from the split search.
    for pid in unique_ids:
        if pid not in cluster_map:
            cluster_map[pid] = pid

    n_clusters = len(set(cluster_map.values()))
    print(f"✅ {len(unique_ids)} proteins -> {n_clusters} clusters at {min_seq_id * 100:.0f}% identity")

    # A protein without sequence is a singleton cluster, so its homologs are NOT grouped
    # with it and may straddle train and test. Such a mapping is never cached: a later
    # run would otherwise reuse it as if complete, and the leak would become permanent.
    no_sequence = [pid for pid in unique_ids if str(pid).split('-')[0].strip() not in sequences]
    if no_sequence:
        print(f"⚠️ {len(no_sequence)} protein(s) without sequence are singleton clusters (their homologs are not "
              f"grouped with them): {no_sequence[:10]}{'...' if len(no_sequence) > 10 else ''}. "
              f"The cluster mapping is NOT cached, so the next run retries them.")
    elif cache_path:
        pd.DataFrame({protein_col: list(cluster_map.keys()), "Cluster_ID": list(cluster_map.values())}).to_csv(cache_path, index=False)
        print(f"Cached cluster mapping to {cache_path}")

    return cluster_map


def protein_cluster_groups(df, protein_col="Protein_ID", min_seq_id=0.3, mmseqs_bin="mmseqs", cluster_cache_path=None):
    """Homology-aware grouping key for every row of df: the MMseqs2 cluster of its
    protein at `min_seq_id` identity, so homologous proteins (paralogs, TrEMBL
    duplicates of a Swiss-Prot entry, ...) always land on the same side of a split.
    Clusters are cached per identity threshold (protein_clusters_id<NN>.csv in the
    working directory unless `cluster_cache_path` is given), so every script that
    splits the same dataset at the same identity gets the same groups.
    Args:
    df (pd.DataFrame): Must contain `protein_col`.
    protein_col (str): Column with UniProt accessions (default: 'Protein_ID').
    min_seq_id (float): Minimum sequence identity, 0-1 (default: 0.3 = 30%).
    mmseqs_bin (str): Path to the mmseqs executable.
    cluster_cache_path (str): Optional explicit cache path.
    Returns:
    pd.Series: Cluster ID per row, aligned with df's index.
    """
    if not 0 < min_seq_id <= 1:
        raise ValueError(f"min_seq_id must be a fraction in (0, 1] (e.g. 0.3 for 30%), got {min_seq_id}")
    if cluster_cache_path is None:
        cluster_cache_path = f"protein_clusters_id{round(min_seq_id * 100)}.csv"
    cluster_map = compute_protein_clusters(
        df, protein_col=protein_col, min_seq_id=min_seq_id,
        mmseqs_bin=mmseqs_bin, cache_path=cluster_cache_path,
    )
    return df[protein_col].map(cluster_map)


def find_balanced_protein_split(
    df,
    protein_col='Protein_ID',
    label_col='Effect',
    n_splits=500,
    test_size=0.2,
    valid_size=0.1,
    random_state=42,
    target_benign_prop=0.4,
    min_benign_prop=0.25,
    min_test_size=2500,
    proteins_of_interest=None,
    min_seq_id=0.3,
    mmseqs_bin="mmseqs",
    cluster_cache_path=None,
):
    """Three-way train / validation / test split, grouped by sequence-similarity cluster
    of `protein_col` (every mutation of a given protein -- and of any homologous
    protein -- stays in a single split).
    TEST: searches across `n_splits` random GroupShuffleSplit seeds for the test set that
    best balances the benign/pathogenic proportion; the clusters of `proteins_of_interest`
    are always added to it.
    VALIDATION: then carved out of the remaining (non-test) clusters, with `random_state`.
    It is what train() uses to pick the best checkpoint, so the test set is only ever
    evaluated once, at the end, and the reported metrics are not optimistically biased.
    This is the single source of truth for the split criteria: create_balanced_dataset
    (used by train.py / valid_binary.py) and split.py both call this function, so a dataset
    split standalone with split.py matches exactly what train.py would produce.
    Args:
    df (pd.DataFrame): Full dataset, must contain `protein_col` and `label_col`.
    protein_col (str): Column used as the grouping key (default: 'Protein_ID').
    label_col (str): Binary label column (default: 'Effect').
    n_splits (int): Number of random seeds to try (default: 500).
    test_size (float): Target proportion of the dataset in the test split (default: 0.2).
    valid_size (float): Target proportion of the WHOLE dataset in the validation split (default: 0.1).
    random_state (int): Base seed for random number generation (default: 42).
    target_benign_prop (float): Desired proportion of benign (label=0) samples in the test set (default: 0.4).
    min_benign_prop (float): Minimum acceptable proportion of benign samples in the test set (default: 0.25).
    min_test_size (int): Preferred minimum number of test rows, for statistical rigor (default: 2500).
    proteins_of_interest (list): Protein IDs whose homology clusters always go to the test set
    (default: constants.PROTEINS_OF_INTEREST).
    min_seq_id (float): Sequence identity threshold (0-1) for the MMseqs2 easy-linclust
    grouping (default: 0.3 = 30%). Homologous proteins (e.g. paralogs) never end up
    split across train and test -- guards against leakage that survives a plain
    per-protein split. Clustering is computed ONCE up front, not per candidate seed.
    mmseqs_bin (str): Path to the mmseqs executable.
    cluster_cache_path (str): Optional cache path for the cluster mapping (see
    protein_cluster_groups).
    Returns:
    train_idx (np.ndarray): Row positions (iloc-style) assigned to train.
    valid_idx (np.ndarray): Row positions (iloc-style) assigned to validation.
    test_idx (np.ndarray): Row positions (iloc-style) assigned to test.
    best_seed (int): Winning seed offset (relative to random_state).
    Raises:
    ValueError: If no seed out of `n_splits` tried satisfies min_benign_prop.
    """
    if proteins_of_interest is None:
        proteins_of_interest = PROTEINS_OF_INTEREST
    if not 0 < valid_size < 1 - test_size:
        raise ValueError(f"valid_size must be in (0, 1 - test_size), got {valid_size} with test_size={test_size}")

    df = df.copy()
    df['_cluster_group'] = protein_cluster_groups(
        df, protein_col=protein_col, min_seq_id=min_seq_id,
        mmseqs_bin=mmseqs_bin, cluster_cache_path=cluster_cache_path,
    )
    group_col = '_cluster_group'
    groups = df[group_col].to_numpy()

    # Clusters of the proteins of interest: forced into test in every candidate split
    absent = [p for p in proteins_of_interest if p not in set(df[protein_col])]
    if absent:
        print(f"⚠️ Proteins of interest not in the dataset (cannot be held out): {absent}")
    forced_groups = set(df.loc[df[protein_col].isin(proteins_of_interest), group_col])
    forced_mask = df[group_col].isin(forced_groups).to_numpy()
    print(f"Proteins of interest {proteins_of_interest}: {len(forced_groups)} homology cluster(s), "
          f"{int(forced_mask.sum())} rows, always in test.")
    # The forced clusters count towards test_size: the random part of the test set is drawn
    # only from the other clusters, sized to fill the rest (instead of adding on top of it)
    rest_idx = np.flatnonzero(~forced_mask)
    forced_frac = forced_mask.mean()
    rest_test_size = (test_size - forced_frac) / (1 - forced_frac) if forced_frac < 1 else 0.0
    if rest_test_size <= 0:
        print(f"⚠️ The proteins of interest alone already take {forced_frac:.1%} of the rows (>= test_size "
              f"{test_size}): the test set will be just their clusters.")

    best_score = -float('inf')
    final_train_idx, final_test_idx, best_seed = None, None, None
    emergency_train_idx, emergency_test_idx, emergency_seed = None, None, None

    print("🔍 Searching for the most balanced protein split...")

    for seed in range(n_splits):
        test_mask = forced_mask.copy()
        if rest_test_size > 0:
            gs = GroupShuffleSplit(n_splits=1, test_size=rest_test_size, random_state=random_state + seed)
            _, rest_test_local = next(gs.split(rest_idx, groups=groups[rest_idx]))
            test_mask[rest_idx[rest_test_local]] = True
        train_idx, test_idx = np.flatnonzero(~test_mask), np.flatnonzero(test_mask)

        test_df_temp = df.iloc[test_idx]

        # QUALITY CRITERIA:
        n_test = len(test_df_temp)
        # Proportion of benign samples (class 0)
        prop_benign = (test_df_temp[label_col] == 0).mean()

        # We want a test split that:
        # 1. Has at least `min_test_size` rows (to be statistically rigorous)
        # 2. The proportion of benign samples is close to `target_benign_prop` (so it's not just noise)
        # 3. Its size is close to `test_size`
        # Scoring: proximity to both targets. (The former n_test * (1 - |...|) rewarded size
        # itself, so out of all the seeds it picked the one with the LARGEST test set.)
        test_frac = n_test / len(df)
        balance_score = -(abs(target_benign_prop - prop_benign) + abs(test_frac - test_size))

        if prop_benign > min_benign_prop:
            if balance_score > best_score:
                if n_test > min_test_size:
                    best_score = balance_score
                    best_seed = seed
                    final_train_idx, final_test_idx = train_idx, test_idx
                else:
                    emergency_seed = seed
                    emergency_train_idx, emergency_test_idx = train_idx, test_idx

    # If no seed satisfies the conditions
    if final_train_idx is None or final_test_idx is None:
        print("⚠️ Warning! No split satisfied the strict filters established.")
        print(f"Ignoring +{min_test_size} row filter")
        if emergency_train_idx is None:
            raise ValueError(
                f"No GroupShuffleSplit seed out of {n_splits} tried satisfied "
                f"min_benign_prop={min_benign_prop}. Relax the constraints or increase n_splits."
            )
        final_train_idx, final_test_idx = emergency_train_idx, emergency_test_idx
        best_seed = emergency_seed

    print(f"✅ Winning seed found!: {best_seed}")

    # Validation carved out of the non-test clusters (valid_size is a fraction of the WHOLE dataset)
    valid_frac_of_rest = valid_size / (len(final_train_idx) / len(df))
    if not 0 < valid_frac_of_rest < 1:
        raise ValueError(f"valid_size={valid_size} does not fit in the {len(final_train_idx)} non-test rows")
    gs_valid = GroupShuffleSplit(n_splits=1, test_size=valid_frac_of_rest, random_state=random_state)
    tr_local, va_local = next(gs_valid.split(final_train_idx, groups=groups[final_train_idx]))
    final_valid_idx = final_train_idx[va_local]
    final_train_idx = final_train_idx[tr_local]

    for name, idx in (("train", final_train_idx), ("valid", final_valid_idx), ("test", final_test_idx)):
        part = df.iloc[idx]
        print(f"  {name}: {len(idx)} rows ({len(idx) / len(df):.1%}), {part[protein_col].nunique()} proteins, "
              f"{part[group_col].nunique()} clusters, benign {(part[label_col] == 0).mean():.1%}")
    return final_train_idx, final_valid_idx, final_test_idx, best_seed


def vocab_mapping(vocab):
    """Fixed word -> index mapping for a categorical vocabulary from constants.py:
    "Unknown" -> 0 (MutationEffectDataset leaves 0 un-offset, as the shared unknown
    token) and every other word -> its 1-based order in `vocab`. Being defined by
    constants.py rather than by the data, it is identical in train.py,
    cross_validate.py, valid_binary.py, predict.py and predict_full_protein.py.
    Args:
    vocab (list): VOCAB_LOCALIZATION, VOCAB_DOMAIN or VOCAB_PTM.
    Returns:
    dict: {word: index}.
    """
    mapping = {"Unknown": 0}
    for name in vocab:
        if name != "Unknown":
            mapping[name] = len(mapping)
    return mapping


def categorical_vocab_size():
    """Size of SenseBERT's shared global_tokenizer: the unknown token plus every
    known class of localization, domain and PTM (same layout as the offsets in
    MutationEffectDataset)."""
    return 1 + sum(len(vocab_mapping(v)) - 1 for v in (VOCAB_LOCALIZATION, VOCAB_DOMAIN, VOCAB_PTM))


def map_to_vocab_idx(series, mapping, column):
    """Maps an assign_keyword-ed column to indices, failing loudly on any value that
    is not in the constants.py vocabulary instead of silently producing NaN."""
    idx = series.map(mapping)
    unknown_values = series[idx.isna()].unique()
    if len(unknown_values) > 0:
        raise ValueError(f"Values in '{column}' not present in its constants.py vocabulary: {list(unknown_values)[:10]}")
    return idx.astype(int)


def idx_to_vocab_word(series, mapping, column):
    """Inverse of map_to_vocab_idx: indices (loc_idx / domain_idx / ptm_idx, as stored in
    the dataframe, i.e. BEFORE the MutationEffectDataset offsets) -> vocabulary words.
    Fails loudly on any index that is not in the mapping."""
    inverse = {i: word for word, i in mapping.items()}
    words = series.map(inverse)
    unknown_idx = series[words.isna()].unique()
    if len(unknown_idx) > 0:
        raise ValueError(f"Indices in '{column}' not present in its constants.py mapping: {list(unknown_idx)[:10]}")
    return words


def encode_categorical_columns(df):
    """Adds the integer columns MutationEffectDataset needs (loc_idx, domain_idx, ptm_idx,
    wt_idx, mut_idx, phenotype_idx) to df IN PLACE, with the fixed constants.py indices.
    Returns (loc_mapping, domain_mapping, ptm_mapping)."""
    loc_mapping = vocab_mapping(VOCAB_LOCALIZATION)
    domain_mapping = vocab_mapping(VOCAB_DOMAIN)
    ptm_mapping = vocab_mapping(VOCAB_PTM)
    df['loc_idx'] = map_to_vocab_idx(df['Localization_Affected'], loc_mapping, 'Localization_Affected')
    df['domain_idx'] = map_to_vocab_idx(df['Domain_Affected'], domain_mapping, 'Domain_Affected')
    df['ptm_idx'] = map_to_vocab_idx(df['Nearest_PTM'], ptm_mapping, 'Nearest_PTM')
    df['wt_idx'] = df['Nomenclature'].apply(lambda x: AA_TO_IDX.get(x[0], 20))
    df['mut_idx'] = df['Nomenclature'].apply(lambda x: AA_TO_IDX.get(x[-1], 20))
    # Most relevant phenotype of each mutation (not a model input; kept in the dataset)
    phenotypes = []
    for phenotype in df['Phenotypes']:
        for p in phenotype:
            if p not in phenotypes:
                phenotypes.append(p)
    phenotype_mapping = {name: i for i, name in enumerate(phenotypes)}
    df['phenotype_idx'] = df['Phenotypes'].apply(lambda x: phenotype_mapping.get(x[0], 0) if x else 0)
    return loc_mapping, domain_mapping, ptm_mapping


def build_loader(part_df, shuffle, graph_store=None, batch_size=128):
    """DataLoader over the rows of `part_df` (already passed through
    encode_categorical_columns). Single place where MutationEffectDataset is built from
    the training dataframe, so train / validation / test (and every CV fold) are
    encoded exactly the same way."""
    num_loc = len(vocab_mapping(VOCAB_LOCALIZATION)) - 1
    num_dom = len(vocab_mapping(VOCAB_DOMAIN)) - 1
    windows = [[AA_TO_IDX.get(aa, 20) for aa in seq_str] for seq_str in part_df["Sequence_Window"].tolist()]
    dataset = MutationEffectDataset(
        esm_reprs=part_df["esm_embedding"].tolist(),
        esm_scores=part_df["esm_score"].tolist(),
        raw_esm_scores=part_df["esm_score_raw"].tolist(),
        ptm_type_labels=part_df["ptm_idx"].tolist(),
        domain_labels=part_df["domain_idx"].tolist(),
        loc_labels=part_df["loc_idx"].tolist(),
        effect_labels=part_df["Effect"].tolist(),
        # Distances keep inf ("no PTM") and NaN ("unknown"); SenseBERT.forward flags them
        distance_to_ptm=ptm_distance_array(part_df).tolist(),
        wt_amino_acid=part_df["wt_idx"].tolist(),
        mut_amino_acid=part_df["mut_idx"].tolist(),
        phenotype_labels=part_df["phenotype_idx"].tolist(),
        num_loc=num_loc,
        num_dom=num_dom,
        sequence_windows=windows,
        closeness=part_df["closeness_3d"].tolist(),
        betweenness=part_df["betweenness_3d"].tolist(),
        salt_bridge=part_df["salt_bridge_3d"].tolist(),
        is_interface=part_df["is_interface_3d"].tolist(),
        ptm_graph_features=ptm_graph_array(part_df),
        **graph_dataset_kwargs(part_df, graph_store),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=True)


def create_balanced_dataset(df, n_splits=500, test_size=0.2, valid_size=0.1, random_state=42, min_seq_id=0.3,
                            graph_store=None, proteins_of_interest=None):
    """Creates the train / validation / test datasets (see find_balanced_protein_split):
    grouped by homology cluster so no protein -- or homolog -- straddles two splits, with
    a reasonably balanced test set that always holds the proteins of interest out.
    Args:
    df (pd.DataFrame): The original DataFrame with all mutations and their features.
    n_splits (int): Number of random seeds to try for the test split (default: 500).
    test_size (float): Proportion of the dataset in the test split (default: 0.2).
    valid_size (float): Proportion of the dataset in the validation split (default: 0.1).
    random_state (int): Base seed for random number generation (default: 42).
    min_seq_id (float): Sequence identity (0-1) above which proteins are grouped together
    so homologs never straddle two splits (default: 0.3 = 30%).
    graph_store (dict): Residue graphs (protein_graph.load_graph_store); None = no graph input.
    proteins_of_interest (list): Always held out in test (default: constants.PROTEINS_OF_INTEREST).
    Returns:
    train_df, valid_df, test_df (pd.DataFrame): The three splits.
    train_loader, valid_loader, test_loader (DataLoader): Their loaders (only train is shuffled).
    vocab_size (int): Total vocabulary size for categorical features (localization, domain, PTM).
    loc_mapping, domain_mapping, ptm_mapping (dict): The fixed constants.py mappings.
    """
    loc_mapping, domain_mapping, ptm_mapping = encode_categorical_columns(df)

    final_train_idx, final_valid_idx, final_test_idx, best_seed = find_balanced_protein_split(
        df, protein_col='Protein_ID', label_col='Effect',
        n_splits=n_splits, test_size=test_size, valid_size=valid_size, random_state=random_state,
        min_seq_id=min_seq_id, proteins_of_interest=proteins_of_interest,
    )

    # Clean copies with reset indices to avoid misalignments
    train_df = df.iloc[final_train_idx].copy().reset_index(drop=True)
    valid_df = df.iloc[final_valid_idx].copy().reset_index(drop=True)
    test_df = df.iloc[final_test_idx].copy().reset_index(drop=True)

    train_loader = build_loader(train_df, shuffle=True, graph_store=graph_store)
    valid_loader = build_loader(valid_df, shuffle=False, graph_store=graph_store)
    test_loader = build_loader(test_df, shuffle=False, graph_store=graph_store)

    vocab_size = categorical_vocab_size()
    return (train_df, valid_df, test_df, train_loader, valid_loader, test_loader,
            vocab_size, loc_mapping, domain_mapping, ptm_mapping)


def search_alpha_missense_scores(df, am_file):
    """Adds AlphaMissense (AM) scores to the mutations DataFrame.
    These scores will later be used for benchmarking.
    Args:
    df (pd.DataFrame): DataFrame containing mutations and their features.
    am_file (str): Path to the AlphaMissense TSV (e.g. AlphaMissense_hg38_modified.tsv).
    Returns:
    df (pd.DataFrame): The same DataFrame but with additional columns for the scores.
    Raises:
    FileNotFoundError: If the AlphaMissense file is not found in the specified path.
    Exception: Any error that occurs during data merging (e.g., missing columns in the CSV).
    """

    # Load AlphaMissense (AM) file
    try:
        am_scores = pd.read_csv(
            am_file,
            sep="\t",
            header=None,
            usecols=[5, 7, 8, 9],
            names=["uniprot_id", "protein_variant", "am_pathogenicity", "am_class"],
            comment="#"
        )
    except FileNotFoundError:
        print("Error: AlphaMissense file not found. Make sure the path is correct.")
        return df

    # Merge test_df with am_scores based on identity columns
    try:
        df = df.merge(
            am_scores[['uniprot_id', 'protein_variant', 'am_pathogenicity', 'am_class']], 
            left_on=['Protein_ID', 'Nomenclature'], 
            right_on=['uniprot_id', 'protein_variant'], 
            how='left'
        )

        # Cleanup: Rename columns for clarity and drop duplicate columns
        df = df.rename(columns={'am_pathogenicity': 'AM_score', 'am_class': 'AM_label'})
        df = df.drop(columns=['uniprot_id', 'protein_variant'])

        # Verify results
        print(f"Mutations found in AM: {df['AM_score'].notna().sum()} out of {len(df)}")
        print(df[['Protein_ID', 'Nomenclature', 'AM_score', 'AM_label']].head())
    except Exception as e:
        print(f"Error merging with AM scores: {e}")
    return df

def search_eve_scores(df, eve_dir):
    """Adds EVE scores to the mutation DataFrame mapping via native UniProt API.

    Tailored to exact EVE column structures and handles mix-type dtypes safely.
    eve_dir is the directory with one EVE CSV per gene (<GENE>_HUMAN.csv).
    """
    path_pattern = os.path.join(eve_dir, "*.csv")

    try:
        file_list = glob.glob(path_pattern)
        if not file_list:
            raise FileNotFoundError(
                f"No CSV files found at path: {path_pattern}"
            )

        # 1. Read local EVE files (added low_memory=False to clean warnings)
        all_dfs = []
        for f in file_list:
            gene_human = os.path.splitext(os.path.basename(f))[0]
            temp_df = pd.read_csv(f, low_memory=False)
            temp_df["gene_file_id"] = gene_human
            all_dfs.append(temp_df)

        eve_scores = pd.concat(all_dfs, ignore_index=True)
        unique_genes = list(eve_scores["gene_file_id"].unique())

        # 2. Query the official UniProt REST API in chunks (BATCH) of 50
        print(
            f"🚀 Mapping {len(unique_genes)} proteins with official UniProt API in batches..."
        )
        gene_mappings = {}
        chunk_size = 50

        for i in range(0, len(unique_genes), chunk_size):
            chunk = unique_genes[i : i + chunk_size]
            query = " OR ".join([f"id:{g}" for g in chunk])
            url = f"https://rest.uniprot.org/uniprotkb/search?query={query}&fields=accession,id&size={chunk_size}"

            try:
                response = http_cache.get(
                    url, headers={"Accept": "application/json"}, timeout=20
                )
                if response.status_code == 200:
                    data = response.json()
                    for result in data.get("results", []):
                        real_id = result.get("primaryAccession")
                        gene_human = result.get("uniProtkbId")
                        if gene_human and real_id:
                            gene_mappings[gene_human] = real_id
            except Exception:
                continue

        # 3. Assign retrieved UniProt ID to EVE data
        eve_scores["uniprot_id"] = eve_scores["gene_file_id"].map(gene_mappings)

        missing = eve_scores[eve_scores["uniprot_id"].isna()][
            "gene_file_id"
        ].unique()
        if len(missing) > 0:
            print(
                f"⚠️ UniProt did not recognize {len(missing)} gene names (they will remain as NaN)."
            )

    except Exception as e:
        print(f"General error processing local files: {e}")
        raise e

    # 4. Ensure 'Nomenclature' column exists in original DataFrame (test_df)
    if "Nomenclature" not in df.columns:
        if "wt_aa" in df.columns and "position" in df.columns and "mt_aa" in df.columns:
            df["Nomenclature"] = (
                df["wt_aa"] + df["position"].astype(str) + df["mt_aa"]
            )
        else:
            raise KeyError(
                "Original DataFrame does not have 'Nomenclature' or the base columns to build it."
            )

    # 5. Merge DataFrames using the actual retrieved structure
    try:
        # Explicitly construct the Nomenclature column in the loaded EVE files
        # using their real column names: 'wt_aa', 'position', 'mt_aa'
        eve_scores["Nomenclature"] = (
            eve_scores["wt_aa"]
            + eve_scores["position"].astype(str)
            + eve_scores["mt_aa"]
        )

        col_score = "EVE_scores_ASM"

        # Perform data merge
        df_merged = df.merge(
            eve_scores[["uniprot_id", "Nomenclature", col_score]],
            left_on=["Protein_ID", "Nomenclature"],
            right_on=["uniprot_id", "Nomenclature"],
            how="left",
        )

        # Standardize final column name to 'eve_score'
        df_merged = df_merged.rename(columns={col_score: "eve_score"})

        # Drop duplicates if a mutation was mapped multiple times due to redundancy in EVE files
        df_merged = df_merged.drop_duplicates(
            subset=["Protein_ID", "Nomenclature"]
        )

        # Clean temporary join columns
        if "uniprot_id" in df_merged.columns:
            df_merged = df_merged.drop(columns=["uniprot_id"])

        mutations_found = df_merged["eve_score"].notna().sum()
        print(
            f"✅ Merge completed successfully. Mutations found with EVE score: {mutations_found} out of {len(df_merged)}"
        )

        return df_merged

    except Exception as e:
        print(f"Critical error while merging DataFrames: {e}")
        raise e

def search_eve_scores_for_concepts(df, eve_dir: str, gene_id: str, col_mutation_df: str):
    """Merges scores from a specific EVE file with the mutations DataFrame

    properly handling NaN values and the base column structure.

    Args:
        df (pd.DataFrame): Your input DataFrame.
        eve_dir (str): Directory with one EVE CSV per gene (<GENE>_HUMAN.csv).
        gene_id (str): Gene/file ID to search (e.g. 'FSHR_HUMAN').
        col_mutation_df (str): Name of the column in YOUR 'df' where mutations are stored (e.g. 'M1A').
    """
    path_pattern = os.path.join(eve_dir, f"{gene_id}.csv")

    # 1. Validate column in your input DataFrame
    if col_mutation_df not in df.columns:
        raise KeyError(
            f"The column '{col_mutation_df}' does not exist in your input DataFrame.\n"
            f"Available columns: {list(df.columns)}"
        )

    df_copy = df.copy()
    df_copy["Nomenclature_JOIN"] = df_copy[col_mutation_df].astype(str)

    try:
        file_list = glob.glob(path_pattern)
        if not file_list:
            raise FileNotFoundError(
                f"No CSV file found for gene '{gene_id}' at path: {path_pattern}"
            )

        file_path = file_list[0]
        gene_file_id = os.path.splitext(os.path.basename(file_path))[0]

        # 2. Read the actual CSV passed (standard comma-separated)
        eve_scores = pd.read_csv(file_path, low_memory=False)
        eve_scores["gene_file_id"] = gene_file_id

        # 3. Quick mapping using UniProt API
        print(
            f"🚀 Mapping protein '{gene_file_id}' with official UniProt API..."
        )
        gene_mappings = {}
        query = f"id:{gene_file_id}"
        url = f"https://rest.uniprot.org/uniprotkb/search?query={query}&fields=accession,id&size=1"

        try:
            response = http_cache.get(
                url, headers={"Accept": "application/json"}, timeout=20
            )
            if response.status_code == 200:
                data = response.json()
                for result in data.get("results", []):
                    real_id = result.get("primaryAccession")
                    uniprot_kb_id = result.get("uniProtkbId")
                    if uniprot_kb_id and real_id:
                        gene_mappings[uniprot_kb_id] = real_id
        except Exception as api_err:
            print(f"⚠️ Error querying UniProt API: {api_err}")

        if gene_file_id in gene_mappings:
            eve_scores["uniprot_id"] = gene_mappings[gene_file_id]
        else:
            eve_scores["uniprot_id"] = gene_file_id

    except Exception as e:
        print(f"General error processing local file: {e}")
        raise e

    # =========================================================================
    # 4. PROCESSING COLUMNS FROM THE ACTUAL CSV
    # =========================================================================
    try:
        # Create 'Nomenclature_JOIN' by combining wt_aa + position + mt_aa (e.g., M + 1 + A -> M1A)
        if (
            "wt_aa" in eve_scores.columns
            and "position" in eve_scores.columns
            and "mt_aa" in eve_scores.columns
        ):
            eve_scores["Nomenclature_JOIN"] = (
                eve_scores["wt_aa"].astype(str)
                + eve_scores["position"].astype(str)
                + eve_scores["mt_aa"].astype(str)
            )
        else:
            raise KeyError(
                "The scores CSV does not contain the expected columns ('wt_aa', 'position', 'mt_aa')."
            )

        # Identify score column with data (preference: EVE_scores_ASM)
        col_score = "EVE_scores_ASM"
        if col_score not in eve_scores.columns:
            # Fallback in case of a different name
            for col in eve_scores.columns:
                if "score" in col.lower():
                    col_score = col
                    break

        # =========================================================================
        # 5. DATAFRAME MERGE (LEFT merge to preserve entire df)
        # =========================================================================
        col_id_original = (
            "Protein_ID"
            if "Protein_ID" in df_copy.columns
            else ("uniprot_id" if "uniprot_id" in df_copy.columns else None)
        )

        # Select required subset of EVE columns for joining
        eve_subset = eve_scores[["uniprot_id", "Nomenclature_JOIN", col_score]]

        if col_id_original:
            df_merged = df_copy.merge(
                eve_subset,
                left_on=[col_id_original, "Nomenclature_JOIN"],
                right_on=["uniprot_id", "Nomenclature_JOIN"],
                how="left",
            )
        else:
            print(
                "ℹ️ No Protein_ID column detected in your df, merging solely on mutation."
            )
            df_merged = df_copy.merge(
                eve_subset[["Nomenclature_JOIN", col_score]],
                on="Nomenclature_JOIN",
                how="left",
            )

        # Rename to final standardized name
        df_merged = df_merged.rename(columns={col_score: "eve_score"})

        # Clean auxiliary join columns
        df_merged = df_merged.drop(columns=["Nomenclature_JOIN"], errors="ignore")
        if "uniprot_id" in df_merged.columns and col_id_original != "uniprot_id":
            df_merged = df_merged.drop(columns=["uniprot_id"])

        # Final count considering many mutations will have NaN (which is normal)
        mutations_found = df_merged["eve_score"].notna().sum()
        print(
            f"✅ Merge completed. Mutations found with real EVE score: {mutations_found} out of {len(df_merged)}"
        )

        return df_merged

    except Exception as e:
        print(f"Critical error while merging DataFrames: {e}")
        raise e

def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, threshold=0.5):
    """One pass over `train_loader` with backpropagation. Returns (mean full loss, accuracy %)."""
    total_train_loss = 0.0
    model.train()
    correct = 0
    total = 0

    pbar = tqdm(train_loader, leave=False)
    pbar.set_description(f"Epoch {epoch+1}")

    for batch in pbar:
        # All data is moved to device
        esm_repr = batch['esm_repr'].to(device)
        ptm_type = batch['ptm_type'].to(device)
        loc = batch['loc_label'].to(device)
        dom = batch['domain_label'].to(device)
        wt = batch['wt_aa'].to(device)
        mut = batch['mut_aa'].to(device)
        dist = batch['distance_to_ptm'].to(device)
        sequence_window = batch['sequence_window'].to(device)

        features = batch['wt_features_3d'].to(device)
        ptm_graph = batch['ptm_graph_features'].to(device)
        graph = batch_graph_to_device(batch, device)

        targets = batch['effect_label'].to(device).float().unsqueeze(1)

        optimizer.zero_grad()

        # Forward pass and loss function calculation
        # NOTE: esm_score is deliberately not passed to the model (see model.py) --
        # it stays available in `batch` for diagnostics elsewhere, just unused here.
        output, concepts, recon_pred, recon_target = model(
            esm_repr, ptm_type, loc, dom, wt, mut, dist, sequence_window, features, ptm_graph, graph=graph
        )

        probs = torch.sigmoid(output)
        loss = loss_fn(output, targets, probs, concepts, criterion, device, epoch,
                        recon_pred=recon_pred, recon_target=recon_target)

        preds = (probs > threshold).float()

        correct += (preds == targets).sum().item()
        total += targets.size(0)
        total_train_loss += loss.item()

        # Backpropagation
        loss.backward()
        optimizer.step()

        # Update progress bar
        acc = 100 * correct / total
        pbar.set_postfix(Loss=f"{loss.item():.4f}", Acc=f"{acc:.2f}%")

    return total_train_loss / max(len(train_loader), 1), 100 * correct / max(total, 1)


def _checkpoint(model, metadata):
    checkpoint = {
        'state_dict': model.state_dict(),
        'esm_dim': model.esm_dim(),
        'vocab_size': model.total_vocab_size()
    }
    if metadata is not None:
        checkpoint.update(metadata)
    return checkpoint


def train(model, train_loader, valid_loader, criterion, optimizer, device, num_epochs=100, save_path='best_model.pth', threshold=0.5, metadata=None):
    """Function for training, evaluation and saving of the best models.
    For each epoch, accuracy and train loss is measured over every batch. Every 5 epochs, the
    VALIDATION AUPRC (pathogenic = positive class) is calculated and the model with the
    highest one is saved. AUPRC is threshold-free, so selection does not depend on the 0.5 cut.
    Validation BCE is still reported to spot overconfidence. The test set must never be passed here: it is evaluated once,
    after training, with the selected checkpoint.
    Args:
    model (nn.Module): PyTorch model to train.
    train_loader (DataLoader): Train dataset loader.
    valid_loader (DataLoader): Validation dataset loader (checkpoint selection).
    criterion (nn.Module): Loss function to optimize.
    optimizer (torch.optim.Optimizer): Optimizer used to update model weights.
    device (torch.device): Device in which training will be performed (CPU or CUDA).
    num_epochs (int): Number of training epochs (default: 100).
    save_path (str): Output path where best model weights will be saved (default: 'best_model.pth').
    Returns:
    int: Epoch (1-based) of the saved checkpoint (best validation AUPRC); 0 if none was saved.
    """

    # AUPRC will start below any achievable value
    best_auprc = -1.0
    best_epoch = 0

    for epoch in range(num_epochs):
        train_loss, _ = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, threshold)

        # Best model is saved every 5 epochs
        if (epoch + 1) % 5 == 0:
            model.eval()

            # Validation AUPRC (checkpoint selection), plus AUC, Spearman, BCE and accuracy
            actual_labels, predictions, val_loss, val_probs, _ = evaluate_model(model, valid_loader, criterion, device, epoch, threshold=threshold)
            val_acc = (np.array(actual_labels) == np.array(predictions)).mean() * 100
            val_auprc = average_precision_score(actual_labels, val_probs)
            val_auc = roc_auc_score(actual_labels, val_probs)
            val_spearman = spearmanr(val_probs, actual_labels).correlation

            print(f"Epoch {epoch+1} | Train Loss (full): {train_loss:.4f} | Val BCE: {val_loss:.4f} | Val Acc: {val_acc:.2f}% "
                  f"| Val AUPRC: {val_auprc:.4f} | Val AUC: {val_auc:.4f} | Val Spearman: {val_spearman:.4f}")

            # Model is saved if the validation AUPRC has improved
            if val_auprc > best_auprc:
                best_auprc = val_auprc
                best_epoch = epoch + 1
                # Validation metrics of the selected checkpoint, stored with it
                val_metrics = {'auprc': float(val_auprc), 'auc': float(val_auc), 'spearman': float(val_spearman),
                               'bce': float(val_loss), 'accuracy': float(val_acc)}
                if save_path is not None:
                    torch.save(_checkpoint(model, {**(metadata or {}), 'best_epoch': best_epoch,
                                                   'val_metrics': val_metrics}), save_path)
                    print(f"New record, saving model to {save_path}")
                else:
                    print(f"Skipping storage of weights")
    return best_epoch


def train_fixed_epochs(model, train_loader, criterion, optimizer, device, num_epochs, save_path, threshold=0.5, metadata=None):
    """Training WITHOUT validation, for the final model fitted on 100% of the data: exactly
    `num_epochs` epochs (typically chosen from the checkpoint epochs of cross-validation,
    since there is no held-out data left for early stopping), then the weights are saved."""
    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, threshold)
        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss (full): {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    torch.save(_checkpoint(model, metadata), save_path)
    print(f"Final model saved to {save_path}")


def assign_keyword(df, vocab, column, device, batch_size=256):
    """Function acting on categorical input classes that have an excessive number of unique values.
    Uses an LLM to classify labels into a reduced number of classes defined in the "vocab" variable.
    Args:
    df (pd.DataFrame): Input dataset for the model.
    vocab (list): Possible predictions of the SapBERT model.
    column (str): Name of the DataFrame column to which the SapBERT model will be applied.
    device (str): Device on which the process will run.
    batch_size (int): Defines the batch size for inference.
    """
    # Load model (SapBERT) and tokenizer
    model_name = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    
    # Internal function to vectorize a list of texts
    def get_embeddings(text_list):
        embeddings = []
        # Process in minibatches to manage Transformer memory
        for i in range(0, len(text_list), batch_size):
            batch_texts = text_list[i:i+batch_size]
            inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
                # Use the [CLS] token (index 0) which contains the sentence semantics
                batch_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(batch_emb)
        return np.vstack(embeddings)
    
    # Convert the target vocabulary to embeddings (vectorized)
    print("🧠 Vectorizing target vocabulary...")
    vocab_embeddings = get_embeddings(vocab)

    # Process only unique elements to reduce computation time
    unique_elements = df[column].dropna().unique().tolist()
    print(f"🧬 Vectorizing {len(unique_elements)} unique elements from column '{column}'...")
    element_embeddings = get_embeddings(unique_elements)
    
    # Take the final class as the one whose embedding has the highest cosine similarity with each element's embedding
    print("📊 Calculating semantic similarity...")
    similarity_matrix = cosine_similarity(element_embeddings, vocab_embeddings)
    closest_indices = np.argmax(similarity_matrix, axis=1)
    
    # Map the element to its prediction
    expert_mapping = {
        elem: vocab[idx] for elem, idx in zip(unique_elements, closest_indices)
    }
    
    expert_mapping[np.nan] = "Unknown"
    if "Unknown" not in vocab:
        expert_mapping[np.nan] = vocab[0] 
    print("✅ Mapping successfully completed.")

    # Return the column transformed to the N-class vocabulary
    return df[column].map(expert_mapping)

def cross_validation_folds(df, num_folds=5, min_seq_id=0.3, valid_size=0.1, random_state=42,
                           proteins_of_interest=None, cluster_cache_path=None):
    """Cross-validation folds shared by cross_validate.py (V2) and train_v1.py (V1):
    StratifiedGroupKFold over MMseqs2 homology clusters (no protein or homolog in two
    splits), with the clusters of ALL the proteins of interest merged into one group, so
    they are held out together in a single fold (the "GPCR fold"). Inside every fold a
    validation split is carved out of the TRAIN clusters only (checkpoint selection), so
    each fold's test set is evaluated once and the mean over folds is unbiased.
    Args:
    df (pd.DataFrame): Dataset (must contain Protein_ID and Effect).
    num_folds (int): Number of folds.
    min_seq_id (float): MMseqs2 identity (0-1) of the homology clusters.
    valid_size (float): Proportion of the WHOLE dataset used as validation in each fold.
    random_state (int): Seed of the fold assignment and of the validation carve-out.
    proteins_of_interest (list): Held out together (default: constants.PROTEINS_OF_INTEREST).
    cluster_cache_path (str): Optional cache of the cluster mapping (see protein_cluster_groups).
    Returns:
    list of dicts, one per fold: {"fold" (1-based), "train_idx", "valid_idx", "test_idx"
    (iloc positions), "holds_out_proteins_of_interest" (bool), "proteins_of_interest_in_test"}.
    """
    if proteins_of_interest is None:
        proteins_of_interest = list(PROTEINS_OF_INTEREST)
    groups = protein_cluster_groups(df, protein_col='Protein_ID', min_seq_id=min_seq_id,
                                    cluster_cache_path=cluster_cache_path).astype(str).to_numpy()
    poi_mask = df['Protein_ID'].isin(proteins_of_interest).to_numpy()
    poi_groups = set(groups[poi_mask])
    groups = np.where(np.isin(groups, list(poi_groups)), "__proteins_of_interest__", groups)

    sgkf = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=random_state)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(sgkf.split(df, y=df['Effect'], groups=groups), start=1):
        valid_frac_of_train = valid_size / (len(train_idx) / len(df))
        if not 0 < valid_frac_of_train < 1:
            raise ValueError(f"valid_size={valid_size} does not fit in fold {fold}'s {len(train_idx)} train rows")
        gs_valid = GroupShuffleSplit(n_splits=1, test_size=valid_frac_of_train, random_state=random_state + fold)
        tr_local, va_local = next(gs_valid.split(train_idx, groups=groups[train_idx]))
        poi_in_test = sorted(set(df['Protein_ID'].iloc[test_idx]) & set(proteins_of_interest))
        folds.append({
            "fold": fold,
            "train_idx": train_idx[tr_local],
            "valid_idx": train_idx[va_local],
            "test_idx": test_idx,
            "holds_out_proteins_of_interest": bool(poi_in_test),
            "proteins_of_interest_in_test": poi_in_test,
        })
        part = df.iloc[test_idx]
        print(f"Fold {fold}/{num_folds}: train {len(tr_local)} | valid {len(va_local)} | test {len(test_idx)} rows, "
              f"{part['Protein_ID'].nunique()} test proteins, benign {(part['Effect'] == 0).mean():.1%}"
              + (f" | PROTEINS OF INTEREST HELD OUT: {poi_in_test}" if poi_in_test else ""))
    absent = [p for p in proteins_of_interest if p not in set(df['Protein_ID'])]
    if absent:
        print(f"⚠️ Proteins of interest not in the dataset: {absent}")
    return folds


def create_dataset_cross_validation(df, num_folds=5, min_seq_id=0.3, graph_store=None, valid_size=0.1, random_state=42,
                                    proteins_of_interest=None):
    """DataLoaders of the cross_validation_folds folds (see there). Returns
    fold_train_loaders, fold_valid_loaders, fold_test_loaders (one per fold) and the
    fold descriptions (which fold holds the proteins of interest out, test indices...)."""
    encode_categorical_columns(df)
    folds = cross_validation_folds(df, num_folds=num_folds, min_seq_id=min_seq_id, valid_size=valid_size,
                                   random_state=random_state, proteins_of_interest=proteins_of_interest)
    fold_train_loaders, fold_valid_loaders, fold_test_loaders = [], [], []
    for f in folds:
        fold_train_loaders.append(build_loader(df.iloc[f["train_idx"]], shuffle=True, graph_store=graph_store))
        fold_valid_loaders.append(build_loader(df.iloc[f["valid_idx"]], shuffle=False, graph_store=graph_store))
        fold_test_loaders.append(build_loader(df.iloc[f["test_idx"]], shuffle=False, graph_store=graph_store))
    return fold_train_loaders, fold_valid_loaders, fold_test_loaders, folds


def evaluate_baseline(df, threshold, score_column, label_column='Effect', criterion='low_pathogenic'):
    # 1. NaN cleanup: Filter DF to retain only rows with valid data in both columns
    # This avoids size mismatches between labels and scores
    df_clean = df.dropna(subset=[score_column, label_column]).copy()
    
    # Ensure score is numeric (in case strings are still present)
    df_clean[score_column] = pd.to_numeric(df_clean[score_column], errors='coerce')
    
    # Drop rows again if to_numeric produced new NaNs due to formatting errors
    df_clean = df_clean.dropna(subset=[score_column])

    # 2. Extract true labels
    tot_labels = df_clean[label_column].astype(float).tolist()
    
    # 3. Extract scores into a PyTorch tensor
    esm_scores = torch.tensor(df_clean[score_column].values, dtype=torch.float32)

    if criterion=='low_pathogenic':
        preds = (esm_scores < threshold).float()
        probs = torch.sigmoid(esm_scores)
    elif criterion == 'high_pathogenic':
        preds = (esm_scores > threshold).float() # 1 is pathogenic and 0 is benign
        probs = 1 - torch.sigmoid(esm_scores)

    # Convert results to lists
    tot_predic = preds.tolist()
    tot_probs = probs.tolist()
    avg_val_loss = 0.0

    print(f"Evaluation completed. Ignored {len(df) - len(df_clean)} rows with null values.")
    
    return tot_labels, tot_predic, avg_val_loss, tot_probs