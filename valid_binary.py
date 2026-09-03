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
from utils_v2 import *

from model_v2 import SenseBERT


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
      default=0.2,
      help='Proportion of entries used in evaluation',
  )
  parser.add_argument(
      '-w',
      '--weights',
      type=str,
      default=None,
      help='Path to the model checkpoint (.pth). If None, defaults to output_path/weights/best_model.pth',
  )

  args = parser.parse_args()
  input_path = args.input
  device = torch.device(args.device)
  test_size = args.test_size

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
    metadata = checkpoint.get('metadata', {})
  else:
    state_dict = checkpoint
    metadata = {}

  # Extraer mappings del metadata si existen
  loc_mapping_saved = metadata.get('loc_mapping', None)
  domain_mapping_saved = metadata.get('domain_mapping', None)
  ptm_mapping_saved = metadata.get('ptm_mapping', None)

  # Load the dataset
  try:
    df = pd.read_pickle(input_path)
  except Exception as e:
    print(f'Missing or corrupted Pickle file. Error: {e}')
    sys.exit(1)

  columnas_con_nulos = [
      'Nearest_PTM',
      'Domain_Affected',
      'Localization_Affected',
  ]
  df[columnas_con_nulos] = df[columnas_con_nulos].fillna('Unknown')
  df['Distance_to_Nearest_PTM'] = pd.to_numeric(
      df['Distance_to_Nearest_PTM'], errors='coerce'
  )
  df = df.dropna()

  ## Vocab definition
  vocab_domain = [
      'Catalytic',
      'Nucleic Acid Binding',
      'Protein Binding',
      'Small Molecule Binding',
      'Structural Architecture',
      'Transmembrane Transporter',
      'Signaling Regulation',
      'Immune Defense',
      'Alpha helix',
      'Beta strand',
      'Disordered',
      'Unknown',
  ]
  vocab_ptm = [
      'O-Glycosylation',
      'N-Glycosylation',
      'Phosphorylation',
      'Ubiquitination',
      'Acetylation',
      'Methylation',
      'Sumoylation',
      'Palmitoylation',
      'Disulfide bond',
      'Proteolytic cleavage',
      'Unknown',
  ]
  vocab_localization = [
      'Intracellular',
      'Transmembrane',
      'Extracellular',
      'Mitochondria',
      'Cytosolic',
      'Nucleus',
      'Ribosomal',
      'Unknown',
  ]

  ## Mapping
  df['Domain_Affected'] = assign_keyword(
      df, vocab_domain, 'Domain_Affected', device
  )
  df['Nearest_PTM'] = assign_keyword(df, vocab_ptm, 'Nearest_PTM', device)
  df['Localization_Affected'] = assign_keyword(
      df, vocab_localization, 'Localization_Affected', device
  )

  # Create dataset splits
  (
      train_df,
      test_df,
      train_loader,
      test_loader,
      vocab_size,
      loc_mapping,
      domain_mapping,
      ptm_mapping,
  ) = create_balanced_dataset(df, test_size=test_size)

  # Priorizar los mappings guardados en el checkpoint para asegurar coherencia exacta
  if loc_mapping_saved is not None:
    loc_mapping = loc_mapping_saved
  if domain_mapping_saved is not None:
    domain_mapping = domain_mapping_saved
  if ptm_mapping_saved is not None:
    ptm_mapping = ptm_mapping_saved

  # =========================================================================
  # 2. INSTANCIACIÓN DEL MODELO Y CARGA DE PESOS
  # =========================================================================
  esm_dim = len(df['esm_embedding'].iloc[0])
  model = SenseBERT(
      esm_dim=esm_dim, total_vocab_size=vocab_size, use_blosum_init=False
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

  # Patch to avoid NaNs
  for loader in [train_loader, test_loader]:
    loader.dataset.distance_to_ptm = torch.nan_to_num(
        loader.dataset.distance_to_ptm, nan=999.0, posinf=999.0, neginf=0.0
    )
    loader.dataset.distance_to_ptm = torch.where(
        loader.dataset.distance_to_ptm > 999,
        torch.tensor(999.0, dtype=loader.dataset.distance_to_ptm.dtype),
        loader.dataset.distance_to_ptm,
    )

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
  AA_TO_IDX = {
      'A': 0,
      'R': 1,
      'N': 2,
      'D': 3,
      'C': 4,
      'Q': 5,
      'E': 6,
      'G': 7,
      'H': 8,
      'I': 9,
      'L': 10,
      'K': 11,
      'M': 12,
      'F': 13,
      'P': 14,
      'S': 15,
      'T': 16,
      'W': 17,
      'Y': 18,
      'V': 19,
      'X': 20,
  }

  df_readable = pd.DataFrame()
  df_readable['Domain'] = test_df['Domain_Affected'].map(domain_mapping)
  df_readable['PTM'] = test_df['Nearest_PTM'].map(ptm_mapping)
  df_readable['Localization'] = test_df['Localization_Affected'].map(
      loc_mapping
  )
  df_readable['WT'] = test_df['Nomenclature'].apply(
      lambda x: AA_TO_IDX.get(x[0], 20)
  )
  df_readable['Mut'] = test_df['Nomenclature'].apply(
      lambda x: AA_TO_IDX.get(x[-1], 20)
  )

  df_dummies = pd.get_dummies(df_readable, prefix=['Domain', 'PTM', 'Loc'])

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


if __name__ == '__main__':
  val_loop()