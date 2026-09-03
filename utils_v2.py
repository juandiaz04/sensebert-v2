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
from model_v2 import MutationEffectDataset
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit, StratifiedGroupKFold
import numpy as np
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import f1_score
import os
import glob
from bioservices import UniProt
import requests

def loss_fn(outputs, targets, probs, concepts, criterion, device, epoch=0):
    """Custom loss function created due to the specific requirements of our dataset.
    The base loss is a BCEWithLogitsLoss, which is calibrated with the following two penalties:
    1. Doubtful predictions penalty: Penalizes predictions that stay close to 0.5 (where the model is unsure), to encourage the model to make clearer decisions.
    2. Concept correlation penalty: Calculates the covariance matrix of the learned concepts in the batch and penalizes cross-correlations (off-diagonal) to encourage each neuron to learn something different and avoid redundant concepts.
    This is necessary because the dimensionality of ESM is much larger than that of the other features, and those embeddings already represent very powerful predictions by themselves. We want the model to attend to the other features to refine those predictions.
    """

    # If for any reason a NaN residue enters the model, we stop it dead in its tracks
    if torch.isnan(outputs).any() or torch.isnan(concepts).any():
        outputs = torch.nan_to_num(outputs, nan=0.0)
        concepts = torch.nan_to_num(concepts, nan=0.0)
        probs = torch.sigmoid(outputs)
    loss_base = criterion(outputs, targets)
                
    # Penalize predictions that stay in the center (close to 0.5)
    penalty_unknown = torch.mean(1.0 - torch.abs(probs - 0.5) * 2)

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

    return loss_base + 0.03 * penalty_unknown + 0.3 * loss_orthogonality

# Model evaluation function
def evaluate_model(model, test_loader, criterion, device, epoch=0, threshold=0.5):
    """Calculates the accuracy and loss of the model on the test set.

    Puts the model in evaluation mode, iterates over the test set without calculating gradients, and accumulates true labels, predictions, probabilities, and loss to calculate final metrics.

    Args:
        threshold (float): The threshold to convert probabilities into binary predictions.

    Returns:
        tot_labels (list): List of true labels.
        tot_predic (list): List of model predictions.
        avg_val_loss (float): Average loss on the test set.
        tot_probs (list): List of predicted probabilities by the model.

    Raises:
        ZeroDivisionError: If the size of the test set is zero, handled during average loss calculation.
    """
    tot_labels = []
    tot_predic = []
    tot_probs = []
    tot_concepts = []
    total_val_loss = 0.0

    model.eval() # Evaluation mode

    with torch.no_grad(): 
        test_correct = 0
        test_total = 0
        pbar = tqdm(test_loader, leave=False)
        pbar.set_description("Evaluating")
        
        for batch in pbar:
            # Move all data to be used for training to CUDA
            esm_repr = batch['esm_repr'].to(device)
            esm_score = batch['esm_score'].to(device)
            ptm_type = batch['ptm_type'].to(device)
            loc = batch['loc_label'].to(device)
            dom = batch['domain_label'].to(device)
            wt = batch['wt_aa'].to(device)
            mut = batch['mut_aa'].to(device)
            dist = batch['distance_to_ptm'].to(device)
            features = batch['wt_features_3d'].to(device)
            #phenotype = batch['phenotype_label'].to(device)
            
            sequence_window = batch['sequence_window'].to(device)
            # Labels as float for BCELoss and shape [Batch, 1]
            targets = batch['effect_label'].to(device).float().unsqueeze(1)

            # Forward pass, collect the output of the concept neurons to generate explainability trees
            test_output, concepts = model(
                esm_repr, esm_score, ptm_type, loc, dom, wt, mut, dist, sequence_window, features
            )
            
            # Obtain probability and most likely class
            probs = torch.sigmoid(test_output)
            predicts = (probs > threshold).float()
            
            # Loss function considering three criteria (FocalLoss, uncertainty penalty, and concept orthogonality)
            loss = loss_fn(test_output, targets, probs, concepts, criterion, device, epoch)
            test_correct += (predicts == targets).sum().item()
            test_total += targets.size(0)
            total_val_loss += loss.item()

            # Return accuracy and loss values
            acc = 100 * test_correct / test_total
            pbar.set_postfix(Accuracy=f"{acc:.2f}%", Loss=f"{loss.item():.4f}")
            
            # Save for final metrics (move to CPU)
            tot_labels.extend(targets.cpu().squeeze().numpy().tolist())
            tot_predic.extend(predicts.cpu().squeeze().numpy().tolist())
            tot_probs.extend(probs.cpu().squeeze().numpy().tolist())
            tot_concepts.extend(concepts.cpu().numpy().tolist())  # Also save concepts for later analysis

    # Print final F1 per class
    f1_per_class = f1_score(tot_labels, tot_predic, average=None) * 100
    f1_pathogenic = f1_per_class[1]
    f1_benign = f1_per_class[0]
    print(f"F1 Benign (Class 0): {f1_benign:.2f}% | F1 Pathogenic (Class 1): {f1_pathogenic:.2f}%")

    # Average loss calculation (as long as there are labels in the batch)
    try:
        avg_val_loss = total_val_loss / len(test_loader)
    except ZeroDivisionError:
        avg_val_loss = 0

    return tot_labels, tot_predic, avg_val_loss, tot_probs, np.array(tot_concepts) if 'tot_concepts' in locals() else None


def create_mapping_from_one(column):
    uniques = [x for x in column.unique() if x != "Unknown"]
    mapping = {"Unknown": 0} # Temporarily set to 0
    for i, name in enumerate(uniques):
        mapping[name] = i + 1
    return mapping


def create_balanced_dataset(df, n_splits=500, test_size=0.2, random_state=42):
    """Creates a balanced training and testing dataset based on proteins.
    This function iteratively searches for different splits of the dataset using GroupShuffleSplit to ensure that the test set has a balanced representation of classes and proteins.
    It is a requirement for any dataset that all mutations corresponding to each protein are in the same split (training or testing) to avoid data leakage. Furthermore, it aims for the test set to have a reasonable proportion of benign and pathogenic mutations, and to include the protein P23945 (target protein).
    Args:
    df (pd.DataFrame): The original DataFrame with all mutations and their features.
    n_splits (int): Number of random seeds to try (default: 500).
    test_size (float): Proportion of the dataset to include in the test split (default: 0.2).
    random_state (int): Base seed for random number generation (default: 42).
    Returns:
    train_df (pd.DataFrame): Training DataFrame with mutations and features.
    test_df (pd.DataFrame): Testing DataFrame with mutations and features.
    train_loader (torch.data.DataLoader): DataLoader for the training set.
    test_loader (torch.data.DataLoader): DataLoader for the testing set.
    vocab_size (int): Total vocabulary size for categorical features (localization, domain, PTM).
    """

    best_score = -float('inf')

    # Create mapping dictionaries for each categorical variable
    loc_mapping = create_mapping_from_one(df['Localization_Affected'])
    domain_mapping = create_mapping_from_one(df['Domain_Affected'])
    ptm_mapping = create_mapping_from_one(df['Nearest_PTM'])

    # Number of classes for each variable
    num_loc_classes = len(loc_mapping) - 1
    num_domain_classes = len(domain_mapping) - 1
    num_ptm_classes = len(ptm_mapping) - 1
    
    print(f"Localization classes (with UNK): {num_loc_classes}")
    print(f"Domain classes (with UNK): {num_domain_classes}")
    print(f"PTM classes (with UNK): {num_ptm_classes}")

    # Dictionary to map phenotypes
    phenotypes = []
    for phenotype in df['Phenotypes']:
        for p in phenotype:
            if p not in phenotypes:
                phenotypes.append(p)

    phenotype_mapping = {name: i for i, name in enumerate(phenotypes)}

    # Map amino acids to integers for the attention mechanism
    AA_TO_IDX = {
        'A': 0, 'R': 1, 'N': 2, 'D': 3, 'C': 4, 'Q': 5, 'E': 6, 'G': 7, 'H': 8, 
        'I': 9, 'L': 10, 'K': 11, 'M': 12, 'F': 13, 'P': 14, 'S': 15, 'T': 16, 
        'W': 17, 'Y': 18, 'V': 19, 'X': 20
    }

    final_train_idx, final_test_idx = None, None

    # Transformations to IDs
    df['loc_idx'] = df['Localization_Affected'].map(loc_mapping)
    df['domain_idx'] = df['Domain_Affected'].map(domain_mapping)
    df['ptm_idx'] = df['Nearest_PTM'].map(ptm_mapping)
    df['wt_idx'] = df['Nomenclature'].apply(lambda x: AA_TO_IDX.get(x[0], 20))
    df['mut_idx'] = df['Nomenclature'].apply(lambda x: AA_TO_IDX.get(x[-1], 20))

    # Most relevant phenotype of each mutation
    df['phenotype_idx'] = df['Phenotypes'].apply(lambda x: phenotype_mapping.get(x[0], 0) if x else 0)

    print("🔍 Searching for the most balanced protein split...")

    # Try 100 different combinations
    for seed in range(n_splits):
        gs = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state + seed)
        train_idx, test_idx = next(gs.split(df, groups=df['Protein_ID']))
        
        test_df_temp = df.iloc[test_idx]
        
        # QUALITY CRITERIA:
        n_test = len(test_df_temp)
        # Proportion of benign samples (class 0)
        prop_benign = (test_df_temp['Effect'] == 0).mean()
        
        # We want a test split that:
        # 1. Has at least 2000 rows (to be statistically rigorous)
        # 2. The proportion of benign samples is close to 30-50% (so it's not just noise)
        # Scoring: rewards size and proximity to a 50/50 balance
        balance_score = n_test * (1 - abs(0.4 - prop_benign)) 
        
        #proteins_of_interest = ["P07550", "P23945", "P22888", "P51681", "P16473"]
        proteins_of_interest = ["P23945"]

        if prop_benign > 0.25 and set(proteins_of_interest).issubset(test_df_temp['Protein_ID'].values):
            if balance_score > best_score:
                if n_test > 2500:
                    best_score = balance_score
                    best_seed = seed
                    final_train_idx, final_test_idx = train_idx, test_idx
                else:
                    emergency_seed = seed
                    emergency_train_idx, emergency_test_idx = train_idx, test_idx

    # If no seed satisfies the conditions
    if final_train_idx is None or final_test_idx is None:
            print("⚠️ Warning! No split satisfied the strict filters established.")
            print("Ignoring +2500 row filter")
            final_train_idx, final_test_idx = emergency_train_idx, emergency_test_idx
            best_seed = emergency_seed

    print(f"✅ Winning seed found!: {best_seed}")
    train_df = df.iloc[final_train_idx].copy() # Force a clean copy
    test_df = df.iloc[final_test_idx].copy()
    
    # Reset Pandas indices completely to avoid misalignments
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(f"\n📊 Statistics of the new Test Set:")

    # Convert to Numpy arrays and impute any ghost NaNs 
    # that might have slipped in due to index misalignment in the final lists.
    # We use 999.0 so the model understands it is an outlier.
    
    train_dist_raw = train_df["Distance_to_Nearest_PTM"].to_numpy()
    test_dist_raw = test_df["Distance_to_Nearest_PTM"].to_numpy()
    
    # Use nan_to_num to intercept both nulls and infinites
    # If it finds an inf, it replaces it with your controlled outlier value (999.0)
    train_dist_list = np.nan_to_num(
        train_dist_raw, 
        nan=999.0, 
        posinf=999.0, 
        neginf=0.0
    ).tolist()
    
    test_dist_list = np.nan_to_num(
        test_dist_raw, 
        nan=999.0, 
        posinf=999.0, 
        neginf=0.0
    ).tolist()
    
    # Encode 20 aa windows around the mutation site as integers
    train_windows_numeric = [
        [AA_TO_IDX.get(aa, 20) for aa in seq_str] 
        for seq_str in train_df["Sequence_Window"].tolist()
    ]

    test_windows_numeric = [
        [AA_TO_IDX.get(aa, 20) for aa in seq_str] 
        for seq_str in test_df["Sequence_Window"].tolist()
    ]

    # Pass these ultra-clean lists when instantiating the DataLoaders:
    train_loader = DataLoader(MutationEffectDataset(
        esm_reprs=train_df["esm_embedding"].tolist(),
        esm_scores=train_df["esm_score"].tolist(),
        raw_esm_scores=train_df["esm_score_raw"].tolist(),
        ptm_type_labels=train_df["ptm_idx"].tolist(),
        domain_labels=train_df["domain_idx"].tolist(),
        loc_labels=train_df["loc_idx"].tolist(),
        effect_labels=train_df["Effect"].tolist(),
        distance_to_ptm=train_dist_list,
        wt_amino_acid=train_df["wt_idx"].tolist(), 
        mut_amino_acid=train_df["mut_idx"].tolist(),
        phenotype_labels=train_df["phenotype_idx"].tolist(),
        num_loc=num_loc_classes,
        num_dom=num_domain_classes,
        sequence_windows=train_windows_numeric,
        closeness = train_df["closeness_3d"].tolist(),
        betweenness = train_df["betweenness_3d"].tolist(),
        salt_bridge = train_df["salt_bridge_3d"].tolist(),
        is_interface=train_df["is_interface_3d"].tolist()
    ), batch_size=128, shuffle=True, num_workers=0, pin_memory=True)

    test_loader = DataLoader(MutationEffectDataset(
        esm_reprs=test_df["esm_embedding"].tolist(),
        esm_scores=test_df["esm_score"].tolist(),
        raw_esm_scores=test_df["esm_score_raw"].tolist(),
        ptm_type_labels=test_df["ptm_idx"].tolist(), 
        domain_labels=test_df["domain_idx"].tolist(),
        loc_labels=test_df["loc_idx"].tolist(),
        effect_labels=test_df["Effect"].tolist(),
        distance_to_ptm=test_dist_list,
        wt_amino_acid=test_df["wt_idx"].tolist(),
        mut_amino_acid=test_df["mut_idx"].tolist(),
        phenotype_labels=test_df["phenotype_idx"].tolist(),
        num_loc=num_loc_classes,
        num_dom=num_domain_classes,
        sequence_windows=test_windows_numeric,
        closeness=test_df["closeness_3d"].tolist(),
        betweenness=test_df["betweenness_3d"].tolist(),
        salt_bridge=test_df["salt_bridge_3d"].tolist(),
        is_interface=test_df["is_interface_3d"].tolist()
    ), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    vocab_size = 1 + num_loc_classes + num_domain_classes + num_ptm_classes
    return train_df, test_df, train_loader, test_loader, vocab_size, loc_mapping, domain_mapping, ptm_mapping

def search_alpha_missense_scores(df):
    """Adds AlphaMissense (AM) scores to the mutations DataFrame.
    These scores will later be used for benchmarking.
    Args:
    df (pd.DataFrame): DataFrame containing mutations and their features.
    Returns:
    df (pd.DataFrame): The same DataFrame but with additional columns for the scores.
    Raises:
    FileNotFoundError: If the AlphaMissense file is not found in the specified path.
    Exception: Any error that occurs during data merging (e.g., missing columns in the CSV).
    """

    # Load AlphaMissense (AM) file
    try:
        am_scores = pd.read_csv(
            "benchmarking_data/AlphaMissense_aa_substitutions.tsv", 
            sep='\t', 
            comment='#'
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

def search_eve_scores(df):
    """Adds EVE scores to the mutation DataFrame mapping via native UniProt API.

    Tailored to exact EVE column structures and handles mix-type dtypes safely.
    """
    path_pattern = "benchmarking_data/variant_files/*.csv"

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
                response = requests.get(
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

def search_eve_scores_for_concepts(df, gene_id: str, col_mutation_df: str):
    """Merges scores from a specific EVE file with the mutations DataFrame

    properly handling NaN values and the base column structure.

    Args:
        df (pd.DataFrame): Your input DataFrame.
        gene_id (str): Gene/file ID to search (e.g. 'FSHR_HUMAN').
        col_mutation_df (str): Name of the column in YOUR 'df' where mutations are stored (e.g. 'M1A').
    """
    path_pattern = f"benchmarking_data/variant_files/{gene_id}.csv"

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
            response = requests.get(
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

def train(model, train_loader, test_loader, criterion, optimizer, device, num_epochs=100, save_path='best_model.pth', threshold=0.5, metadata=None):
    """Function for training, evaluation and saving of the best models.
    For each epoch, accuracy and train loss is measured over every batch. Every 5 epochs, validation loss and accuracy is calculated and model with lowest loss is saved.
    Args:
    model (nn.Module): PyTorch model to train.
    train_loader (DataLoader): Train dataset loader.
    test_loader (DataLoader): Test dataset loader.
    criterion (nn.Module): Loss function to optimize.
    optimizer (torch.optim.Optimizer): Optimizer used to update model weights.
    device (torch.device): Device in which training will be performed (CPU or CUDA).
    num_epochs (int): Number of training epochs (default: 100).
    save_path (str): Output path where best model weights will be saved (default: 'best_model.pth').
    """
    
    # Loss will start with infinity
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        total_train_loss = 0.0
        model.train()
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, leave=False)
        pbar.set_description(f"Epoch {epoch+1}")
        
        for batch in pbar:
            # All data is moved to device
            esm_repr = batch['esm_repr'].to(device)
            esm_score = batch['esm_score'].to(device)
            ptm_type = batch['ptm_type'].to(device)
            loc = batch['loc_label'].to(device)
            dom = batch['domain_label'].to(device)
            wt = batch['wt_aa'].to(device)
            mut = batch['mut_aa'].to(device)
            dist = batch['distance_to_ptm'].to(device)
            sequence_window = batch['sequence_window'].to(device)

            features = batch['wt_features_3d'].to(device)

            targets = batch['effect_label'].to(device).float().unsqueeze(1)

            optimizer.zero_grad()

            # Forward pass and loss function calculation
            output, concepts = model(
                esm_repr, esm_score, ptm_type, loc, dom, wt, mut, dist, sequence_window, features
            )
            
            probs = torch.sigmoid(output)
            loss = loss_fn(output, targets, probs, concepts, criterion, device)
            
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

        # Best model is saved every 5 epochs
        if (epoch + 1) % 5 == 0:
            model.eval()

            # Accuracy and loss over both training and validation sets
            actual_labels, predictions, val_loss, _, _ = evaluate_model(model, test_loader, criterion, device, epoch, threshold=threshold)
            val_acc = (np.array(actual_labels) == np.array(predictions)).mean() * 100
                    
            print(f"Epoch {epoch+1} | Train Loss: {total_train_loss / len(train_loader):.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            
            # Model is saved if loss has improved
            if val_loss < best_loss:
                best_loss = val_loss
                checkpoint = {
                    'state_dict': model.state_dict(),
                    'esm_dim': model.esm_dim(),
                    'vocab_size': model.total_vocab_size()
                }
                if metadata is not None:
                    checkpoint.update(metadata)
            
                if save_path is not None:
                    torch.save(checkpoint, save_path)
                    print(f"New record, saving model to {save_path}")
                else:
                    print(f"Skipping storage of weights")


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

def create_dataset_cross_validation(df, num_folds=5):
    """Creates a dataset ready for cross-validation, using a defined number of groups. The proportion of samples assigned to test set is 1/num_folds
    Args:
    df (pd.DataFrame): DataFrame containing all mutations and training features
    num_folds (int): Number of test groups in which the algorithm will divide the dataset
    Returns:
    fold_train_loaders (List): List containing the train loaders (DataLoader(MutationEffectDataset)) for each split
    fold_test_loaders (List): List containing the test loaders (DataLoader(MutationEffectDataset)) for each split
    """

    # Create mapping dictionaries for each categorical variable
    loc_mapping = create_mapping_from_one(df['Localization_Affected'])
    domain_mapping = create_mapping_from_one(df['Domain_Affected'])
    ptm_mapping = create_mapping_from_one(df['Nearest_PTM'])

    # Number of classes for each variable
    num_loc_classes = len(loc_mapping) - 1
    num_domain_classes = len(domain_mapping) - 1
    num_ptm_classes = len(ptm_mapping) - 1
    
    print(f"Localization classes (with UNK): {num_loc_classes}")
    print(f"Domain classes (with UNK): {num_domain_classes}")
    print(f"PTM classes (with UNK): {num_ptm_classes}")

    # Dictionary to map phenotypes
    phenotypes = []
    for phenotype in df['Phenotypes']:
        for p in phenotype:
            if p not in phenotypes:
                phenotypes.append(p)

    phenotype_mapping = {name: i for i, name in enumerate(phenotypes)}

    # Map amino acids to integers for the attention mechanism
    AA_TO_IDX = {
        'A': 0, 'R': 1, 'N': 2, 'D': 3, 'C': 4, 'Q': 5, 'E': 6, 'G': 7, 'H': 8, 
        'I': 9, 'L': 10, 'K': 11, 'M': 12, 'F': 13, 'P': 14, 'S': 15, 'T': 16, 
        'W': 17, 'Y': 18, 'V': 19, 'X': 20
    }

    # Transformations to IDs
    df['loc_idx'] = df['Localization_Affected'].map(loc_mapping)
    df['domain_idx'] = df['Domain_Affected'].map(domain_mapping)
    df['ptm_idx'] = df['Nearest_PTM'].map(ptm_mapping)
    df['wt_idx'] = df['Nomenclature'].apply(lambda x: AA_TO_IDX.get(x[0], 20))
    df['mut_idx'] = df['Nomenclature'].apply(lambda x: AA_TO_IDX.get(x[-1], 20))

    df['phenotype_idx'] = df['Phenotypes'].apply(lambda x: phenotype_mapping.get(x[0], 0) if x else 0)

    # StratifiedGroupKFold configuration
    sgkf = StratifiedGroupKFold(n_splits=num_folds)

    fold_train_loaders = []
    fold_test_loaders = []
    print(f"Generating {num_folds} balanced folds")

    # Iterating over all folds in sgkf
    for fold, (train_idx, test_idx) in enumerate(sgkf.split(df, y=df['Effect'], groups=df['Protein_ID'])):
    
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]
        
        print(f"\n📊 --- FOLD {fold + 1}/{num_folds} ---")
        print(f"  - Train: {len(train_df)} samples | Test: {len(test_df)} samples")
        print(f"  - Unique proteins in Test Set: {test_df['Protein_ID'].nunique()}")
        print(f"  - Proportion of benign mutations in Test Set:\n{test_df['Effect'].value_counts(normalize=True).to_dict()}")

        # 2. Data extraction for this specific Fold
        train_esm_reprs = train_df["esm_embedding"].tolist()
        train_esm_scores = train_df["esm_score"].tolist()
        train_esm_scores_raw = train_df["esm_score_raw"].tolist()

        test_esm_reprs = test_df["esm_embedding"].tolist()
        test_esm_scores = test_df["esm_score"].tolist()
        test_esm_scores_raw = test_df["esm_score_raw"].tolist()

        # 3. Processing sequence windows for this Fold
        train_windows_numeric = [
            [AA_TO_IDX.get(aa, 20) for aa in seq_str] 
            for seq_str in train_df["Sequence_Window"].tolist()
        ]

        test_windows_numeric = [
            [AA_TO_IDX.get(aa, 20) for aa in seq_str] 
            for seq_str in test_df["Sequence_Window"].tolist()
        ]

        # Distances to nearest PTM (Avoiding NaN)
        train_dist_clean = np.nan_to_num(train_df["Distance_to_Nearest_PTM"].to_numpy(), nan=999.0, posinf=999.0, neginf=0.0).tolist()
        test_dist_clean = np.nan_to_num(test_df["Distance_to_Nearest_PTM"].to_numpy(), nan=999.0, posinf=999.0, neginf=0.0).tolist()

        # 4. DataLoader creation for this Fold
        train_loader = DataLoader(MutationEffectDataset(
            esm_reprs=train_esm_reprs,
            esm_scores=train_esm_scores,
            raw_esm_scores=train_esm_scores_raw,
            ptm_type_labels=train_df["ptm_idx"].tolist(),
            domain_labels=train_df["domain_idx"].tolist(),
            loc_labels=train_df["loc_idx"].tolist(),
            effect_labels=train_df["Effect"].tolist(),
            distance_to_ptm=train_dist_clean,
            wt_amino_acid=train_df["wt_idx"].tolist(), 
            mut_amino_acid=train_df["mut_idx"].tolist(),
            phenotype_labels=train_df["phenotype_idx"].tolist(),
            num_loc=num_loc_classes,
            num_dom=num_domain_classes,
            sequence_windows=train_windows_numeric,
            closeness = train_df["closeness_3d"].tolist(),
            betweenness = train_df["betweenness_3d"].tolist(),
            salt_bridge = train_df["salt_bridge_3d"].tolist(),
            is_interface=train_df["is_interface_3d"].tolist()
        ), batch_size=128, shuffle=True, num_workers=0, pin_memory=True)

        test_loader = DataLoader(MutationEffectDataset(
            esm_reprs=test_esm_reprs,
            esm_scores=test_esm_scores,
            raw_esm_scores=test_esm_scores_raw,
            ptm_type_labels=test_df["ptm_idx"].tolist(), 
            domain_labels=test_df["domain_idx"].tolist(),
            loc_labels=test_df["loc_idx"].tolist(),
            effect_labels=test_df["Effect"].tolist(),
            distance_to_ptm=test_dist_clean,
            wt_amino_acid=test_df["wt_idx"].tolist(),
            mut_amino_acid=test_df["mut_idx"].tolist(),
            phenotype_labels=test_df["phenotype_idx"].tolist(),
            num_loc=num_loc_classes,
            num_dom=num_domain_classes,
            sequence_windows=test_windows_numeric,
            closeness=test_df["closeness_3d"].tolist(),
            betweenness=test_df["betweenness_3d"].tolist(),
            salt_bridge=test_df["salt_bridge_3d"].tolist(),
            is_interface=test_df["is_interface_3d"].tolist()
            ), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)

        # Save loaders into their respective lists
        fold_train_loaders.append(train_loader)
        fold_test_loaders.append(test_loader)

    return fold_train_loaders, fold_test_loaders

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