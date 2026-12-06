#!/usr/bin/env python3
"""
cross_validate_resume.py
===========================================================================
Finishes an interrupted scripts/cross_validate.py run IN PLACE: takes the fold split of
that run (<run-dir>/cross_validation/folds.json), trains only the folds that were not
finished, re-evaluates the finished ones from their saved weights, rewrites the
cross-validation summary and then trains the final model on 100% of the data.

Fold status, from the files of the run:
  - finished:    weights + fold<k>_metrics.json (or, in runs made before that file
                 existed, weights + confusion_matrix_fold<k>.png) -> re-evaluated only;
  - interrupted: weights but no evaluation -> trained again from scratch (an optimizer
                 state is not saved, so a fold cannot be continued mid-way);
  - pending:     no weights -> trained.
--retrain-folds forces given folds to be trained again.

Split: the TEST proteins of every fold are read from folds.json, so the test sets are
exactly those of the original run. The validation proteins are also read from it when
present (runs of the current cross_validate.py); for older runs they are rebuilt with the
same procedure (GroupShuffleSplit over the homology clusters, seed + fold), which gives
the same validation split as long as the homology clusters are the same -- if the
cluster cache was recomputed in between it can differ slightly (still drawn from the
fold's train side only, so the test set stays unseen).

Training arguments: read from <run-dir>/args.json when the run saved it; otherwise pass
the SAME arguments as the original command (learning rate, epochs, --graphs, ...).

Usage:
```
python scripts/cross_validate_resume.py --run-dir results_cv/ --input dataset.pkl --device cuda [--dry-run]
python scripts/cross_validate_resume.py --run-dir results_cv/ --input dataset.pkl --device cuda \
    --cv-epochs 60 --learning-rate 1e-6 --graphs graph_store/    # run without args.json
```
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from sensebert.cv import (
    TRAINING_ARGS, add_training_args, build_model, common_metadata, evaluate_fold, fold_metrics_path,
    fold_weights_path, load_fold_weights, preprocess_dataset, summarize_cv, train_final_model, train_fold,
)
from sensebert.protein_graph import load_graph_store
from sensebert.utils import build_loader, categorical_vocab_size, encode_categorical_columns, protein_cluster_groups


def rebuild_folds(df, folds_info, args, proteins_of_interest):
    """Fold dicts (same format as utils.cross_validation_folds) from folds.json."""
    test_sets = [set(f["test_proteins"]) for f in folds_info["folds"]]
    all_test = set().union(*test_sets)
    if sum(len(s) for s in test_sets) != len(all_test):
        sys.exit("folds.json is inconsistent: a protein is in the test set of more than one fold.")
    data_proteins = set(df["Protein_ID"])
    not_in_any_fold = data_proteins - all_test
    if not_in_any_fold:
        sys.exit(f"{len(not_in_any_fold)} protein(s) of this dataset are in no fold of the previous run "
                 f"(e.g. {sorted(not_in_any_fold)[:5]}): it is not the dataset that run was made with.")
    gone = all_test - data_proteins
    if gone:
        print(f"⚠️ {len(gone)} protein(s) of the previous split are not in this dataset any more "
              f"(e.g. {sorted(gone)[:5]}) -- the folds are rebuilt without them.")

    groups = None
    if any("valid_proteins" not in f for f in folds_info["folds"]):
        print("folds.json has no validation proteins (run from an older cross_validate.py): rebuilding the "
              "validation splits with the original procedure (same homology clusters -> same split).")
        groups = protein_cluster_groups(df, protein_col="Protein_ID", min_seq_id=args.min_seq_id).astype(str).to_numpy()
        poi_groups = set(groups[df["Protein_ID"].isin(proteins_of_interest).to_numpy()])
        groups = np.where(np.isin(groups, list(poi_groups)), "__proteins_of_interest__", groups)

    folds = []
    for f in folds_info["folds"]:
        test_mask = df["Protein_ID"].isin(f["test_proteins"]).to_numpy()
        test_idx, train_side = np.flatnonzero(test_mask), np.flatnonzero(~test_mask)
        if "valid_proteins" in f:
            valid_mask = df["Protein_ID"].isin(f["valid_proteins"]).to_numpy()
            if (valid_mask & test_mask).any():
                sys.exit(f"folds.json is inconsistent: fold {f['fold']} has proteins in both validation and test.")
            valid_idx, train_idx = np.flatnonzero(valid_mask), np.flatnonzero(~valid_mask & ~test_mask)
        else:
            valid_frac = args.valid_size / (len(train_side) / len(df))
            gs = GroupShuffleSplit(n_splits=1, test_size=valid_frac, random_state=args.seed + f["fold"])
            tr_local, va_local = next(gs.split(train_side, groups=groups[train_side]))
            train_idx, valid_idx = train_side[tr_local], train_side[va_local]
        folds.append({
            "fold": f["fold"], "train_idx": train_idx, "valid_idx": valid_idx, "test_idx": test_idx,
            "holds_out_proteins_of_interest": f["holds_out_proteins_of_interest"],
            "proteins_of_interest_in_test": f.get("proteins_of_interest_in_test", []),
        })
        if "n_test" in f and f["n_test"] != len(test_idx):
            print(f"⚠️ Fold {f['fold']}: {len(test_idx)} test rows now vs {f['n_test']} in the original run.")
    return folds


def fold_status(cv_path, fold):
    weights = fold_weights_path(cv_path, fold["fold"], fold["holds_out_proteins_of_interest"])
    if not os.path.exists(weights):
        return "pending"
    evaluated = (os.path.exists(fold_metrics_path(cv_path, fold["fold"]))
                 or os.path.exists(os.path.join(cv_path, "figures", f"confusion_matrix_fold{fold['fold']}.png")))
    return "finished" if evaluated else "interrupted"


def main():
    parser = argparse.ArgumentParser(description="Finish an interrupted cross_validate.py run, training only the unfinished folds")
    parser.add_argument('--run-dir', required=True, help='Output directory of the previous cross_validate.py run')
    parser.add_argument('-i', '--input', required=True, help='The SAME dataset pickle the run was made with')
    parser.add_argument('--retrain-folds', nargs='*', type=int, default=[], help='Folds to train again even if finished')
    parser.add_argument('--dry-run', action='store_true', help='Only report the status of every fold')
    add_training_args(parser)

    # Training arguments of the original run, as defaults (anything given explicitly wins)
    known, _ = parser.parse_known_args()
    args_file = os.path.join(known.run_dir, "args.json")
    if os.path.exists(args_file):
        with open(args_file) as fh:
            saved = json.load(fh)
        parser.set_defaults(**{k: v for k, v in saved.items() if k in TRAINING_ARGS})
        print(f"Training arguments of the original run read from {args_file}")
    else:
        print("⚠️ The run has no args.json: make sure the training arguments given here are the SAME as in the "
              "original command (learning rate, epochs, --graphs, --free-objective, ...).")
    args = parser.parse_args()

    output_path = args.run_dir.rstrip('/')
    cv_path = os.path.join(output_path, "cross_validation")
    with open(os.path.join(cv_path, "folds.json")) as fh:
        folds_info = json.load(fh)
    args.num_folds = len(folds_info["folds"])
    proteins_of_interest = folds_info.get("proteins_of_interest") or args.proteins_of_interest
    print("Arguments: " + ", ".join(f"{k}={getattr(args, k)}" for k in TRAINING_ARGS if hasattr(args, k)))

    df = pd.read_pickle(args.input)
    df = preprocess_dataset(df, args.device)
    encode_categorical_columns(df)
    folds = rebuild_folds(df, folds_info, args, proteins_of_interest)
    gpcr_folds = [f["fold"] for f in folds if f["holds_out_proteins_of_interest"]]

    status = {f["fold"]: fold_status(cv_path, f) for f in folds}
    for fold in args.retrain_folds:
        status[fold] = "retrain"
    print("\nFold status: " + " | ".join(
        f"{k}: {v}" + (" (GPCR)" if k in gpcr_folds else "") for k, v in sorted(status.items())))
    if args.dry_run:
        return

    for sub in ("weights", "figures", "metrics"):
        os.makedirs(os.path.join(cv_path, sub), exist_ok=True)
    vocab_size = categorical_vocab_size()
    esm_dim = len(df["esm_embedding"].iloc[0])
    common_meta = common_metadata(args, proteins_of_interest)
    graph_store = load_graph_store(args.graphs) if args.graphs else None

    fold_metrics, roc_curves, best_epochs = [], [], []
    for fold in folds:
        fold_idx, is_gpcr = fold["fold"], fold["holds_out_proteins_of_interest"]
        train_loader = build_loader(df.iloc[fold["train_idx"]], shuffle=True, graph_store=graph_store)
        valid_loader = build_loader(df.iloc[fold["valid_idx"]], shuffle=False, graph_store=graph_store)
        test_loader = build_loader(df.iloc[fold["test_idx"]], shuffle=False, graph_store=graph_store)
        print(f"\n{'=' * 60}\nFOLD {fold_idx}/{args.num_folds} [{status[fold_idx]}]"
              + ("  (GPCR fold: proteins of interest held out)" if is_gpcr else "") + f"\n{'=' * 60}")

        if status[fold_idx] == "finished":
            # Same model shell, then the saved weights and statistics (buffers) on top
            model, _, criterion = build_model(args, train_loader, graph_store, esm_dim, vocab_size)
            checkpoint = load_fold_weights(model, fold_weights_path(cv_path, fold_idx, is_gpcr), args.device)
            best_epoch = checkpoint.get("best_epoch")
            print(f"Already trained (checkpoint epoch: {best_epoch or 'unknown'}) -- re-evaluating its test split.")
        else:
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
    main()
