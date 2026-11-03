#!/usr/bin/env python3
"""
train.py
===========================================================================
Pipeline for training SenseBERT, a model that integrates ESM structural embeddings with context information
Usage:
```
python train.py --input <PKL_FILE> --output <OUTPUT_DIR> [--num-epochs <NUM_EPOCHS> --learning-rate <LEARNING_RATE> --device <cuda/cpu> --test-size <TEST_SIZE>]
```

Example:
```
python train.py --input dataset.pkl --output results/ --num-epochs 100 --learning-rate 1e-6 --device cuda --test-size 0.2
```

Author: Juan Díaz Lara, Alejandro Rodríguez González, Ernestina Menasalvas Ruiz, Paloma Tejera Nevado
Contact: juan.diaz.lara@alumnos.upm.es
Groups: Medical Data Analytics Laboratory (MEDAL), Universidad Politécnica de Madrid (UPM)
License: MIT License
Version: 1.0
Maintainer: Juan Díaz Lara
"""

# Data preprocessing, training and evaluation
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from tqdm import tqdm
import numpy as np
from sensebert.utils import *
from sensebert.model import SenseBERT, MutationEffectDataset, TOKEN_GROUP_NAMES, FREE_OBJECTIVES
from sensebert.protein_graph import load_graph_store
from sensebert.constants import AA_TO_IDX, VOCAB_DOMAIN, VOCAB_PTM, VOCAB_LOCALIZATION, PROTEINS_OF_INTEREST
from scipy.stats import spearmanr

# PCA and result visualization
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve, average_precision_score
import seaborn as sns

# Decision tree
from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import plot_tree

# Command line interface
import argparse
import os
import sys


def training_loop():
    parser = argparse.ArgumentParser(
        prog="Train SenseBERT",
        description="Script for training SenseBERT, a model that integrates ESM structural embeddings with context information"
    )

    # Args: input and output files, and training hyperparameters
    parser.add_argument('-i', '--input', type=str, required=True, help='PKL file containing your dataset')
    parser.add_argument('-o', '--output', type=str, required=True, help='Directory where you want to save your figures and weights')
    parser.add_argument('-n', '--num-epochs', type=int, default=100)
    parser.add_argument('-lr', '--learning-rate', type=float, default=1e-6)
    parser.add_argument('-d', '--device', type=str, choices=['cuda', 'cpu'], default='cpu')
    parser.add_argument('--test-size', type=float, default=0.2, help='Proportion of the entries held out as TEST (evaluated once, at the end)')
    parser.add_argument('--valid-size', type=float, default=0.1, help='Proportion of the entries used as VALIDATION (checkpoint selection) (default: 0.1)')
    parser.add_argument('--proteins-of-interest', nargs='+', default=None, help='Protein IDs whose homology clusters always go to the test set (default: constants.PROTEINS_OF_INTEREST)')
    parser.add_argument('--min-seq-id', type=float, default=0.3, help='Minimum sequence identity (0-1) for grouping homologous proteins on the same side of the split (default: 0.3 = 30%%)')
    parser.add_argument('--drop-tokens', nargs='*', default=[], choices=TOKEN_GROUP_NAMES, help='Ablation: input token groups the model is trained (and later evaluated) without, e.g. --drop-tokens window ptm_type ptm_distance')
    parser.add_argument('--graphs', type=str, default=None, help='Residue graph store directory (compute_protein_graph.py). If given, SenseBERT also encodes the 3D neighbourhood of each mutation; if omitted, the model is trained without it')
    parser.add_argument('--free-objective', type=str, default='recon', choices=FREE_OBJECTIVES, help='Objective of the free concept neurons: recon (regress the 4 structural descriptors), mlm (recover a masked context token, self-supervised) or none (only the batch penalties; ablation) (default: recon)')
    parser.add_argument('--mlm-prob', type=float, default=0.5, help='With --free-objective mlm: fraction of each training batch with one masked context token (default: 0.5)')

    args = parser.parse_args()
    input_path = args.input
    base_path = args.output.rstrip('/')
    num_epochs = args.num_epochs
    learning_rate = args.learning_rate
    device = args.device
    test_size = args.test_size

    output_path = base_path
    i = 0
    while os.path.exists(os.path.join(output_path)):
        i += 1
        output_path = f"{base_path}_{i}"

    # Creamos únicamente las carpetas reales que vas a utilizar
    os.makedirs(os.path.join(output_path, "weights"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "figures"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "explainability"), exist_ok=True)

    # Load the dataset
    try:
        df = pd.read_pickle(input_path)
    except Exception as e:
        print(f"El archivo no existe o no tiene la extensión correcta. Error: {e}")
        sys.exit()

    # Null categorical values are labeled as "Unknown"; NaN/inf in PTM distances and 3D features are kept (see clean_null_values)
    df = clean_null_values(df)

    # A pretrained model is used to map UniProt labels to a small number of terms, to ease training.
    # Vocabularies (and the index of each term) are defined once in constants.py.
    df["Domain_Affected"] = assign_keyword(df, VOCAB_DOMAIN, "Domain_Affected", device)
    df["Nearest_PTM"] = assign_keyword(df, VOCAB_PTM, "Nearest_PTM", device)
    df["Localization_Affected"] = assign_keyword(df, VOCAB_LOCALIZATION, "Localization_Affected", device)

    # Create a balanced dataset (Recuperando diccionarios dinámicos)
    graph_store = load_graph_store(args.graphs) if args.graphs else None

    proteins_of_interest = args.proteins_of_interest or PROTEINS_OF_INTEREST
    (train_df, valid_df, test_df, train_loader, valid_loader, test_loader,
     vocab_size, loc_mapping, domain_mapping, ptm_mapping) = create_balanced_dataset(
        df, test_size=test_size, valid_size=args.valid_size, min_seq_id=args.min_seq_id,
        graph_store=graph_store, proteins_of_interest=proteins_of_interest,
    )

    # Reconstruction target / graph input stats fit on the train split only (never on test_loader)
    recon_mean, recon_std = compute_recon_stats(train_loader)
    input_stats = compute_input_stats(train_loader)
    graph_3d_mean, graph_3d_std = graph_3d_stats_for(train_loader, graph_store)

    # Base model that will be used for training
    esm_dim = len(df["esm_embedding"].iloc[0])
    model = SenseBERT(
        esm_dim=esm_dim, total_vocab_size=vocab_size, use_blosum_init=True,
        recon_mean=recon_mean, recon_std=recon_std, **input_stats,
        use_graph=graph_store is not None, graph_3d_mean=graph_3d_mean, graph_3d_std=graph_3d_std,
        dropped_tokens=args.drop_tokens,
        free_objective=args.free_objective, mlm_prob=args.mlm_prob,
    )
    if args.drop_tokens:
        print(f"Ablation: training WITHOUT the input token group(s) {args.drop_tokens}")
    model.to(device)

    # Define optimizer and loss function
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01, eps=1e-3*learning_rate)
    num_benign = (train_df["Effect"] == 0).sum()
    num_pathogenic = (train_df["Effect"] == 1).sum()
    weight = num_benign/num_pathogenic
    class_weights = torch.tensor([weight]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights) # Binary loss function

    # NOTE: PTM distances (inf = no PTM, NaN = unknown) and 3D features (NaN = no
    # structure) are deliberately left as-is: SenseBERT.forward encodes them with
    # indicator flags, and NaN 3D targets are masked out of the reconstruction loss.

    # 🌟 Preparamos los metadatos biológicos estructurales para la función train
    meta_entrenamiento = {
        'loc_mapping': loc_mapping,
        'domain_mapping': domain_mapping,
        'ptm_mapping': ptm_mapping,
        'use_graph': graph_store is not None,
        'dropped_tokens': list(args.drop_tokens),  # informative; the model applies it from its token_drop_mask buffer
        'free_objective': args.free_objective,  # informative; loaders read it from the weights (model.free_objective_of)
        'mlm_prob': args.mlm_prob,
        # Everything valid_binary.py needs to rebuild exactly this split
        'min_seq_id': args.min_seq_id,
        'test_size': test_size,
        'valid_size': args.valid_size,
        'proteins_of_interest': list(proteins_of_interest),
    }

    master_weights_path = os.path.join(output_path, "weights", "best_model.pth")
    
    # 🌟 Ejecutar el entrenamiento pasándole los mapeos en el nuevo argumento 'metadata'
    # La propia función train se encargará de guardarlo todo junto en caliente
    # Checkpoint selection on VALIDATION; the test set is only evaluated once, below
    train(
        model, train_loader, valid_loader, criterion, optimizer,
        device=device, num_epochs=num_epochs, save_path=master_weights_path,
        metadata=meta_entrenamiento
    )

    # train() only checkpoints every 5 epochs; guard against short/quick-iteration runs
    # (e.g. --num-epochs below 5, or not a multiple of 5) leaving no file to load below
    if not os.path.exists(master_weights_path):
        print(f"Aviso: no se generó checkpoint en {num_epochs} épocas (no llegó a un múltiplo de 5). Guardando pesos actuales.")
        torch.save({
            'state_dict': model.state_dict(),
            'esm_dim': model.esm_dim(),
            'vocab_size': model.total_vocab_size(),
            **meta_entrenamiento,
        }, master_weights_path)

    # Volvemos a cargar los mejores pesos que guardó la función train para la evaluación final
    checkpoint_final = torch.load(master_weights_path, map_location=device, weights_only=False)
    state_dict_final = checkpoint_final["state_dict"] if "state_dict" in checkpoint_final else checkpoint_final
    model.load_state_dict(state_dict_final)
    model.to(device)
    print(f"Loaded optimal checkpoint from '{master_weights_path}' for final metrics verification.")

    # Inferencia y cálculo de métricas finales
    tot_labels, tot_predic, _, tot_probs, concepts = evaluate_model(model, test_loader, criterion, device)

    cm = confusion_matrix(tot_labels, tot_predic, labels=[0,1], normalize='true')

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, cmap='Blues', fmt='.2f', 
                xticklabels=['Benign', 'Pathogenic'], 
                yticklabels=['Benign', 'Pathogenic'])
    plt.xlabel('Predicted effect')
    plt.ylabel('Label')
    plt.title('Confusion matrix')
    plt.savefig(os.path.join(output_path, "figures", "confusion_matrix.png"))
    plt.close()

    # Detailed classification report
    print(classification_report(tot_labels, tot_predic, labels=[0,1], target_names=['Benign', 'Pathogenic']))

    # Spearman score
    spearman, p_value = spearmanr(tot_probs, tot_labels)
    print(f"Spearman rank correlation score: {spearman:.4f}, p={p_value:.4f}")

    # AUC and PR curves
    fpr, tpr, thresholds = roc_curve(tot_labels, tot_probs)
    roc_auc = auc(fpr, tpr)
    ap_resultado = average_precision_score(tot_labels, tot_probs)
    precision, recall, _ = precision_recall_curve(tot_labels, tot_probs)

    ### ROC curve
    plt.figure(figsize=(6,4))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)')
    plt.ylabel('Tasa de Verdaderos Positivos (Recall)')
    plt.title('Curva ROC')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(output_path, "figures", "ROC_curve.png"))
    plt.close()

    ### PR curve
    plt.figure(figsize=(6,4))
    plt.plot(recall, precision, color='blue', lw=2, label = f'Precision-Recall curve (AP = {ap_resultado:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall curve')
    plt.ylim([0.0, 1.05])
    plt.legend(loc="lower left")
    plt.savefig(os.path.join(output_path, "figures", "PR_curve.png"))
    plt.close()

    # Explainability of the concept layer
    # (these columns already hold the constants.py vocabulary terms as text)
    df_readable = pd.DataFrame()
    df_readable['Domain'] = test_df['Domain_Affected']
    df_readable['PTM'] = test_df['Nearest_PTM']
    df_readable['Localization'] = test_df['Localization_Affected']
    df_readable['WT'] = test_df['Nomenclature'].apply(lambda x: AA_TO_IDX.get(x[0], 20))
    df_readable['Mut'] = test_df['Nomenclature'].apply(lambda x: AA_TO_IDX.get(x[-1], 20))

    df_dummies = pd.get_dummies(df_readable, prefix=['Domain', 'PTM', 'Loc'])

    X_test_base = test_df[['esm_score', 'Distance_to_Nearest_PTM', 'ptm_graph_dist_min', 'ptm_graph_count_radius', 'ptm_graph_density', 'closeness_3d', 'betweenness_3d', 'salt_bridge_3d']].reset_index(drop=True)
    X_all_clean = pd.concat([X_test_base, df_dummies.reset_index(drop=True)], axis=1)
    X_all_clean = X_all_clean.replace([np.inf, -np.inf], [999, -999]).fillna(0)
    X_all_clean.columns = X_all_clean.columns.astype(str)

    for i in range(concepts.shape[1]): # Iterates over the first five concept neurons (focused on the binary task)
        y_concept = concepts[:, i]
        
        arbol_justo = DecisionTreeRegressor(max_depth=3, random_state=42)
        arbol_justo.fit(X_all_clean, y_concept)

        # Tree visualization
        plt.figure(figsize=(22, 10))
        plot_tree(
            arbol_justo, 
            feature_names=X_all_clean.columns, 
            filled=True, 
            rounded=True, 
            fontsize=11
        )
        plt.title(f'Decision tree for neuron {i}', fontsize=20)
        plt.savefig(os.path.join(output_path, "explainability", f"tree_neuron_{i}.png"), bbox_inches='tight')
        plt.close()
        
        print(f"Decision tree saved to: {output_path}/explainability/tree_neuron_{i}.png")


if __name__ == "__main__":
    training_loop()