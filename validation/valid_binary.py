#!/usr/bin/env python3
"""
valid_binary.py
===========================================================================
Pipeline for the validation of SenseBERT using a binary classification task. This script loads a pre-trained SenseBERT model, evaluates it on a specified dataset, and generates various performance metrics and visualizations.
Usage:
```bash
python valid_binary.py --input <PKL_FILE> --output <OUTPUT_DIR> [--device <cuda/cpu> --test-size <TEST_SIZE> --weights <WEIGHTS_PATH>]
```

Example:
```bash
python valid_binary.py --input dataset.pkl --output results/ --device cuda --test-size 0.2 --weights weights/best_model.pth
```

Author: Juan Díaz Lara, Alejandro Rodríguez González, Ernestina Menasalvas Ruiz, Paloma Tejera Nevado
Contact: juan.diaz.lara@alumnos.upm.es
Groups: Medical Data Analytics Laboratory (MEDAL), Universidad Politécnica de Madrid (UPM)
License: MIT License
Version: 1.0
Maintainer: Juan Díaz Lara
"""

# Data preprocessing, training and evaluation
import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    auc
)

# PCA and result visualization
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sensebert.utils import *
from sensebert.constants import AA_TO_IDX, VOCAB_DOMAIN, VOCAB_PTM, VOCAB_LOCALIZATION, PROTEINS_OF_INTEREST

from sensebert.model import SenseBERT, free_objective_of
from sensebert.protein_graph import load_graph_store


def val_loop():
  parser = argparse.ArgumentParser(
      prog='Validate SenseBERT',
      description=(
          'Script for evaluating SenseBERT using saved weights and metadata'
      ),
  )

  # Args: input and output files
  parser.add_argument(
      '-i', '--input', type=str, help='PKL file containing your dataset'
  )
  parser.add_argument(
        '-o',
        '--output',
        type=str,
        help='Directory where you want to save your figures and weights',
    )
  parser.add_argument(
      '-d',
      '--device',
      type=str,
      choices=['cuda', 'cpu'],
      default='cuda' if torch.cuda.is_available() else 'cpu',
  )
  parser.add_argument(
      '--test-size',
      type=float,
      default=None,
      help='Proportion of entries in the test split. Must match training; if omitted, taken from the checkpoint (or 0.2)',
  )
  parser.add_argument(
      '--valid-size',
      type=float,
      default=None,
      help='Proportion of entries in the validation split. Must match training; if omitted, taken from the checkpoint (or 0.1)',
  )
  parser.add_argument(
      '--proteins-of-interest',
      nargs='+',
      default=None,
      help='Proteins always held out in test. Must match training; if omitted, taken from the checkpoint '
           '(or constants.PROTEINS_OF_INTEREST)',
  )
  parser.add_argument(
      '-w',
      '--weights',
      type=str,
      default=None,
      help='Path to the model checkpoint (.pth). If None, defaults to output_path/weights/best_model.pth',
  )
  parser.add_argument(
      '--min-seq-id',
      type=float,
      default=None,
      help='Minimum sequence identity (0-1) for grouping homologous proteins on the same side of the split. '
           'Must match training to reproduce its split; if omitted, taken from the checkpoint (or 0.3 = 30%%)',
  )
  parser.add_argument(
      '--graphs',
      type=str,
      default=None,
      help='Residue graph store directory (compute_protein_graph.py); required if the checkpoint was trained with it',
  )

  args = parser.parse_args()
  input_path = args.input
  device = torch.device(args.device)

  output_path = args.output

  # Ruta de los pesos por defecto o especificada por argumento
  weights_path = (
      args.weights
      if args.weights
      else os.path.join(output_path, 'weights', 'best_model.pth')
  )

  # Creating subdirectories into the result path
  os.makedirs(os.path.join(output_path, 'figures'), exist_ok=True)
  os.makedirs(os.path.join(output_path, 'explainability'), exist_ok=True)

  # =========================================================================
  # 1. CARGA DEL CHECKPOINT Y EXTRACCIÓN DE METADATOS (COMPATIBILIDAD TRAIN_ONLY)
  # =========================================================================
  if not os.path.exists(weights_path):
    print(f'Error: El archivo de pesos no existe en {weights_path}')
    sys.exit(1)

  print(f'Loading checkpoint from: {weights_path}')
  checkpoint = torch.load(weights_path, map_location=device, weights_only=False)

  # Manejo robusto de si el .pth es un dict compuesto o solo el state_dict
  if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
    state_dict = checkpoint['state_dict']
    trained_meta = checkpoint
  else:
    state_dict = checkpoint
    trained_meta = {}

  # The split is only reproducible with exactly the split parameters used in training:
  # taken from the checkpoint unless given explicitly (then warn if they differ)
  def split_param(name, given, default):
    trained = trained_meta.get(name)
    if given is None:
      return trained if trained is not None else default
    if trained is not None and trained != given:
      print(f'⚠️ --{name.replace("_", "-")} {given} differs from the {trained} used in training: '
            'the splits will not match the training ones (possible leakage).')
    return given

  # Checkpoints of cross_validate.py were not trained on train.py's split: their test-set
  # metrics here would not be on unseen data
  if trained_meta.get('trained_on_all_data'):
    print('⚠️ This is the FINAL model of cross_validate.py, trained on 100% of the data: it has seen every '
          'test mutation below, so these metrics are NOT a performance estimate. Report the cross-validation '
          'metrics (cross_validation/metrics/cv_summary.csv) instead; use this model for inference.')
  elif trained_meta.get('cv_fold') is not None:
    print(f"⚠️ This is the checkpoint of CV fold {trained_meta['cv_fold']}, trained on a different split than "
          "the one rebuilt here: part of this test set was in its training data. Its unbiased metrics are the "
          "ones cross_validate.py computed on its own fold.")

  min_seq_id = split_param('min_seq_id', args.min_seq_id, 0.3)
  test_size = split_param('test_size', args.test_size, 0.2)
  valid_size = split_param('valid_size', args.valid_size, 0.1)
  proteins_of_interest = split_param('proteins_of_interest', args.proteins_of_interest, list(PROTEINS_OF_INTEREST))
  print(f'Split: test {test_size}, valid {valid_size}, homology grouping at {min_seq_id * 100:.0f}% identity, '
        f'held-out proteins {proteins_of_interest}')

  # Residue graph: needed exactly when the checkpoint has a graph encoder
  uses_graph = any(k.startswith('graph_encoder.') for k in state_dict)
  if uses_graph and not args.graphs:
    print('Error: this checkpoint was trained with the residue graph -- pass --graphs <graph store directory>')
    sys.exit(1)
  graph_store = load_graph_store(args.graphs) if uses_graph else None

  # Load the dataset
  try:
    df = pd.read_pickle(input_path)
  except Exception as e:
    print(f'Missing or corrupted Pickle file. Error: {e}')
    sys.exit(1)

  # Exactly the same null handling as train.py: required both for the same feature
  # conventions (NaN/inf kept for PTM distances and 3D features, flagged in
  # SenseBERT.forward) and for the split search to see the same rows -> same split.
  df = clean_null_values(df)

  ## Mapping (vocabularies and term indices are defined once in constants.py)
  df['Domain_Affected'] = assign_keyword(
      df, VOCAB_DOMAIN, 'Domain_Affected', device
  )
  df['Nearest_PTM'] = assign_keyword(df, VOCAB_PTM, 'Nearest_PTM', device)
  df['Localization_Affected'] = assign_keyword(
      df, VOCAB_LOCALIZATION, 'Localization_Affected', device
  )

  # Create dataset splits (same train / valid / test as training)
  (
      train_df,
      valid_df,
      test_df,
      train_loader,
      valid_loader,
      test_loader,
      vocab_size,
      loc_mapping,
      domain_mapping,
      ptm_mapping,
  ) = create_balanced_dataset(
      df, test_size=test_size, valid_size=valid_size, min_seq_id=min_seq_id,
      graph_store=graph_store, proteins_of_interest=proteins_of_interest,
  )

  # =========================================================================
  # 2. INSTANCIACIÓN DEL MODELO Y CARGA DE PESOS
  # =========================================================================
  esm_dim = len(df['esm_embedding'].iloc[0])
  # Graph input stats come from the checkpoint's buffers via load_state_dict
  model = SenseBERT(
      esm_dim=esm_dim, total_vocab_size=vocab_size, use_blosum_init=False, use_graph=uses_graph,
      free_objective=free_objective_of(state_dict),
  )
  model.load_state_dict(state_dict)
  model.to(device)
  model.eval()

  # Define loss function for evaluation
  num_benign = (train_df['Effect'] == 0).sum()
  num_pathogenic = (train_df['Effect'] == 1).sum()
  weight = num_benign / num_pathogenic if num_pathogenic > 0 else 1.0
  class_weights = torch.tensor([weight]).to(device)
  criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)

  # =========================================================================
  # 3. EVALUACIÓN Y CÁLCULO DE MÉTRICAS
  # =========================================================================
  tot_labels, tot_predic, _, tot_probs, concepts = evaluate_model(
      model, test_loader, criterion, device
  )

  # Matrix de confusión
  cm = confusion_matrix(
      tot_labels, tot_predic, labels=[0, 1], normalize='true'
  )
  plt.figure(figsize=(6, 4))
  sns.heatmap(
      cm,
      annot=True,
      cmap='Blues',
      fmt='.2f',
      xticklabels=['Benign', 'Pathogenic'],
      yticklabels=['Benign', 'Pathogenic'],
  )
  plt.xlabel('Predicted effect')
  plt.ylabel('Label')
  plt.title('Confusion matrix')
  plt.savefig(os.path.join(output_path, 'figures', 'confusion_matrix.png'))
  plt.close()

  # Detailed classification report
  print(
      classification_report(
          tot_labels,
          tot_predic,
          labels=[0, 1],
          target_names=['Benign', 'Pathogenic'],
          digits=4
      )
  )

  # Spearman score
  spearman, p_value = spearmanr(tot_probs, tot_labels)
  print(f'Spearman rank correlation score: {spearman:.4f}, p={p_value:.4f}')

  # Curvas ROC y PR
  fpr, tpr, _ = roc_curve(tot_labels, tot_probs)
  roc_auc = auc(fpr, tpr)
  ap_resultado = average_precision_score(tot_labels, tot_probs)
  precision, recall, _ = precision_recall_curve(tot_labels, tot_probs)

  plt.figure(figsize=(6, 4))
  plt.plot(
      fpr,
      tpr,
      color='darkorange',
      lw=2,
      label=f'ROC curve (AUC = {roc_auc:.3f})',
  )
  plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
  plt.xlim([0.0, 1.0])
  plt.ylim([0.0, 1.05])
  plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)')
  plt.ylabel('Tasa de Verdaderos Positivos (Recall)')
  plt.title('Curva ROC')
  plt.legend(loc='lower right')
  plt.savefig(os.path.join(output_path, 'figures', 'ROC_curve.png'))
  plt.close()

  plt.figure(figsize=(6, 4))
  plt.plot(
      recall,
      precision,
      color='blue',
      lw=2,
      label=f'Precision-Recall curve (AP = {ap_resultado:.3f})',
  )
  plt.xlabel('Recall')
  plt.ylabel('Precision')
  plt.title('Precision-Recall curve')
  plt.ylim([0.0, 1.05])
  plt.legend(loc='lower left')
  plt.savefig(os.path.join(output_path, 'figures', 'PR_curve.png'))
  plt.close()

  # =========================================================================
  # 4. EXPLICABILIDAD DE LA CAPA DE CONCEPTOS
  # =========================================================================
 # Invertir el mapeo para tener los nombres de texto en el árbol
  inv_domain = {v: k for k, v in domain_mapping.items()}
  inv_ptm = {v: k for k, v in ptm_mapping.items()}
  inv_loc = {v: k for k, v in loc_mapping.items()}

  df_readable = pd.DataFrame()
  df_readable['Domain'] = test_df['Domain_Affected'].map(domain_mapping).map(inv_domain).astype(str)
  df_readable['PTM'] = test_df['Nearest_PTM'].map(ptm_mapping).map(inv_ptm).astype(str)
  df_readable['Localization'] = test_df['Localization_Affected'].map(loc_mapping).map(inv_loc).astype(str)
  df_readable['WT'] = test_df['Nomenclature'].apply(lambda x: AA_TO_IDX.get(x[0], 20))
  df_readable['Mut'] = test_df['Nomenclature'].apply(lambda x: AA_TO_IDX.get(x[-1], 20))

  df_dummies = pd.get_dummies(
    df_readable,
    columns=['Domain', 'PTM', 'Localization'],
    prefix=['Domain', 'PTM', 'Loc']
  )
  X_test_base = test_df[
      ['esm_score', 'Distance_to_Nearest_PTM']
  ].reset_index(drop=True)
  X_all_clean = pd.concat(
      [X_test_base, df_dummies.reset_index(drop=True)], axis=1
  )
  X_all_clean = X_all_clean.replace([np.inf, -np.inf], [999, -999]).fillna(0)
  X_all_clean.columns = X_all_clean.columns.astype(str)

  for i in range(concepts.shape[1]):
    y_concept = concepts[:, i]
    arbol_justo = DecisionTreeRegressor(max_depth=3, random_state=42)
    arbol_justo.fit(X_all_clean, y_concept)

    plt.figure(figsize=(22, 10))
    plot_tree(
        arbol_justo,
        feature_names=X_all_clean.columns,
        filled=True,
        rounded=True,
        fontsize=11,
        impurity=False,
    )
    plt.title(f'Decision tree for neuron {i}', fontsize=20)
    plt.savefig(
        os.path.join(output_path, 'explainability', f'tree_neuron_{i}.pdf'),
        bbox_inches='tight',
    )
    plt.close()

    print(
        f'Decision tree saved to: {output_path}/explainability/tree_neuron_{i}.pdf'
    )

  # (Outside the per-neuron loop: previously indented inside it, so the full-dataset
  # inference and export below ran once per concept neuron.)
  print(">>> Evaluando y guardando predicciones para el dataset completo...")

  # 1. Crear un DataLoader secuencial con todas las variantes (sin shuffle)
  full_loader = torch.utils.data.DataLoader(
      torch.utils.data.ConcatDataset([train_loader.dataset, valid_loader.dataset, test_loader.dataset]),
      batch_size=test_loader.batch_size,
      shuffle=False
  )

  # 2. Inferencia global
  full_labels, full_preds, _, full_probs, full_concepts = evaluate_model(
      model, full_loader, criterion, device
  )

  # 3. Concatenar los DataFrames en el mismo orden del DataLoader
  df_evaluated = pd.concat([train_df, valid_df, test_df], ignore_index=True)

  # 4. Asignar las columnas de salida
  df_evaluated['sensebert_score'] = full_probs
  df_evaluated['sensebert_pred'] = full_preds
  df_evaluated['vector_conceptos'] = list(full_concepts)

  # Indicar qué partición correspondió a cada variante (las métricas y el clustering
  # que se reporten deben usar solo split == 'test')
  df_evaluated['split'] = ['train'] * len(train_df) + ['valid'] * len(valid_df) + ['test'] * len(test_df)

  # 5. Exportar a disco en CSV y PKL
  results_csv = os.path.join(output_path, "all_predictions_scores.csv")
  results_pkl = os.path.join(output_path, "all_predictions_scores.pkl")

  df_evaluated.to_csv(results_csv, index=False)
  df_evaluated.to_pickle(results_pkl)

  print(f"Predicciones guardadas exitosamente en:\n  - {results_csv}\n  - {results_pkl}")

if __name__ == '__main__':
  val_loop()