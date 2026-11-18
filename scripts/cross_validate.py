#!/usr/bin/env python3
"""
cross_validate.py
===========================================================================
K-fold cross-validation of SenseBERT (V2), followed by the FINAL model trained on 100%
of the data.

1. Cross-validation (utils.cross_validation_folds): StratifiedGroupKFold over MMseqs2
   homology clusters, with every protein of interest (FSHR, TSHR, ADRB2 by default)
   held out together in ONE fold -- the "GPCR fold". Inside each fold a validation
   split (train clusters only) selects the checkpoint; the fold's test set is
   evaluated once. Weights: <output>/cross_validation/weights/fold_<k>_best_model.pth,
   with the suffix _GPCR_heldout on the GPCR fold (also written to
   cross_validation/folds.json, the metrics table and the checkpoint itself).
2. Final model: trained on ALL the data for --final-epochs epochs (default: the median
   checkpoint epoch of the folds), without validation or test, so its expected
   performance is the cross-validation one. Weights: <output>/final/weights/final_model.pth.

The run's arguments (args.json) and full fold assignment (folds.json) are saved, so an
interrupted run can be finished with scripts/cross_validate_resume.py.

Usage:
```
python scripts/cross_validate.py --input dataset.pkl --output results_cv/ --num-folds 5 \
    --cv-epochs 60 --final-epochs 50 --learning-rate 1e-6 --device cuda [--graphs graph_store/]
```
"""

import argparse
import os
import sys

import pandas as pd

from sensebert.constants import PROTEINS_OF_INTEREST
from sensebert.cv import (
    add_training_args, common_metadata, evaluate_fold, preprocess_dataset, save_args, summarize_cv,
    train_final_model, train_fold, write_folds_json,
)
from sensebert.protein_graph import load_graph_store
from sensebert.utils import categorical_vocab_size, create_dataset_cross_validation


def run_cv():
    parser = argparse.ArgumentParser(
        prog="Cross-validate SenseBERT",
        description="K-fold cross-validation of SenseBERT over homology clusters, then the final model on 100% of the data."
    )
    parser.add_argument('-i', '--input', type=str, required=True, help='PKL file containing your dataset')
    parser.add_argument('-o', '--output', type=str, required=True, help='Directory where results (weights, figures, metrics) will be stored')
    add_training_args(parser)
    args = parser.parse_args()

    base_path = args.output.rstrip('/')
    output_path = base_path
    i = 0
    while os.path.exists(output_path):
        i += 1
        output_path = f"{base_path}_{i}"
    cv_path = os.path.join(output_path, "cross_validation")
    for sub in ("weights", "figures", "metrics"):
        os.makedirs(os.path.join(cv_path, sub), exist_ok=True)
    save_args(output_path, args)

    try:
        df = pd.read_pickle(args.input)
    except Exception as e:
        print(f"El archivo no existe o no tiene la extensión correcta. Error: {e}")
        sys.exit()

    df = preprocess_dataset(df, args.device)
    vocab_size = categorical_vocab_size()
    esm_dim = len(df["esm_embedding"].iloc[0])
    proteins_of_interest = args.proteins_of_interest or list(PROTEINS_OF_INTEREST)
    common_meta = common_metadata(args, proteins_of_interest)

    print(f"Generando {args.num_folds} folds por grupo de homología al {args.min_seq_id * 100:.0f}% de identidad "
          f"(StratifiedGroupKFold), con las proteínas de interés {proteins_of_interest} juntas en un mismo fold...")
    graph_store = load_graph_store(args.graphs) if args.graphs else None
    fold_train_loaders, fold_valid_loaders, fold_test_loaders, folds = create_dataset_cross_validation(
        df, num_folds=args.num_folds, min_seq_id=args.min_seq_id, graph_store=graph_store,
        valid_size=args.valid_size, random_state=args.seed, proteins_of_interest=proteins_of_interest,
    )
    gpcr_folds = write_folds_json(cv_path, df, folds, proteins_of_interest)
    print(f"GPCR fold (proteins of interest held out of train): {gpcr_folds}")

    fold_metrics, roc_curves, best_epochs = [], [], []
    for fold, train_loader, valid_loader, test_loader in zip(folds, fold_train_loaders, fold_valid_loaders, fold_test_loaders):
        fold_idx, is_gpcr = fold["fold"], fold["holds_out_proteins_of_interest"]
        print(f"\n{'=' * 60}\nFOLD {fold_idx}/{args.num_folds}"
              + ("  (GPCR fold: proteins of interest held out)" if is_gpcr else "") + f"\n{'=' * 60}")
        model, criterion, best_epoch = train_fold(args, df, fold, train_loader, valid_loader, graph_store,
                                                  esm_dim, vocab_size, cv_path, common_meta)
        best_epochs.append(best_epoch)
        row, roc = evaluate_fold(model, test_loader, criterion, args, cv_path, fold_idx, is_gpcr, best_epoch)
        fold_metrics.append(row)
        roc_curves.append(roc)

    summarize_cv(cv_path, fold_metrics, roc_curves, args.num_folds, gpcr_folds)

    if not args.skip_final:
        train_final_model(args, df, graph_store, esm_dim, vocab_size, output_path, common_meta, best_epochs, gpcr_folds)
    print(f"\nResultados guardados en: {output_path}")


if __name__ == "__main__":
    run_cv()
