#!/usr/bin/env python3
"""
cv.py
===========================================================================
Pieces of the SenseBERT (V2) cross-validation shared by scripts/cross_validate.py and
scripts/cross_validate_resume.py, so that a resumed run trains, evaluates and writes
its outputs exactly like an uninterrupted one.

Layout of a run directory (<output>/):
  args.json                                   training arguments of the run
  cross_validation/folds.json                 fold assignment (test and validation proteins)
  cross_validation/weights/fold_<k>_best_model[_GPCR_heldout].pth
  cross_validation/metrics/fold<k>_metrics.json   written once fold k is fully evaluated
  cross_validation/metrics/cv_fold_metrics.csv, cv_summary.csv
  cross_validation/figures/...
  final/weights/final_model.pth               model trained on 100% of the data
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import (
    auc, average_precision_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score,
    matthews_corrcoef, roc_curve,
)

from sensebert.constants import PROTEINS_OF_INTEREST, VOCAB_DOMAIN, VOCAB_LOCALIZATION, VOCAB_PTM
from sensebert.model import FREE_OBJECTIVES, TOKEN_GROUP_NAMES, SenseBERT
from sensebert.utils import (
    assign_keyword, build_loader, clean_null_values, compute_input_stats, compute_recon_stats, evaluate_model,
    graph_3d_stats_for, train, train_fixed_epochs, vocab_mapping,
)

# Arguments that define how a model is trained (saved in args.json, reused on resume)
TRAINING_ARGS = ["num_folds", "cv_epochs", "final_epochs", "learning_rate", "threshold", "min_seq_id", "valid_size",
                 "proteins_of_interest", "seed", "drop_tokens", "graphs", "free_objective", "mlm_prob"]


def add_training_args(parser):
    """Command-line options shared by cross_validate.py and cross_validate_resume.py."""
    parser.add_argument('-k', '--num-folds', type=int, default=5, help='Number of CV folds (default: 5)')
    parser.add_argument('-n', '--cv-epochs', '--num-epochs', dest='cv_epochs', type=int, default=60, help='Maximum training epochs per CV fold; the checkpoint is chosen on the fold validation every 5 epochs, so use a multiple of 5 (default: 60)')
    parser.add_argument('--final-epochs', type=int, default=None, help='Epochs of the final model trained on 100%% of the data (default: median checkpoint epoch of the CV folds)')
    parser.add_argument('--skip-final', action='store_true', help='Only run the cross-validation (no final model)')
    parser.add_argument('-lr', '--learning-rate', type=float, default=1e-6)
    parser.add_argument('-d', '--device', type=str, choices=['cuda', 'cpu'], default='cpu')
    parser.add_argument('-t', '--threshold', type=float, default=0.5, help='Decision threshold for binary predictions')
    parser.add_argument('--min-seq-id', type=float, default=0.3, help='Minimum sequence identity (0-1) for grouping homologous proteins in the same fold (default: 0.3 = 30%%)')
    parser.add_argument('--valid-size', type=float, default=0.1, help='Proportion of the whole dataset used, inside each fold, as nested VALIDATION for checkpoint selection (default: 0.1)')
    parser.add_argument('--proteins-of-interest', nargs='+', default=None, help=f'Proteins held out together, with their homologs, in one CV fold (default: {PROTEINS_OF_INTEREST})')
    parser.add_argument('--seed', type=int, default=42, help='Seed of the fold assignment (default: 42)')
    parser.add_argument('--drop-tokens', nargs='*', default=[], choices=TOKEN_GROUP_NAMES, help='Ablation: input token groups the model is trained (and evaluated) without, e.g. --drop-tokens window ptm_type ptm_distance')
    parser.add_argument('--graphs', type=str, default=None, help='Residue graph store directory (compute_protein_graph.py); if omitted, the model is trained without the residue graph')
    parser.add_argument('--free-objective', type=str, default='recon', choices=FREE_OBJECTIVES, help='Objective of the free concept neurons: recon (regress the 4 structural descriptors), mlm (recover a masked context token, self-supervised) or none (only the batch penalties; ablation) (default: recon)')
    parser.add_argument('--mlm-prob', type=float, default=0.5, help='With --free-objective mlm: fraction of each training batch with one masked context token (default: 0.5)')


def preprocess_dataset(df, device):
    """Mirrors the cleaning/keyword-mapping steps used in train.py, so cross-validation
    folds are built on the exact same feature space used for standard training."""
    df = clean_null_values(df)

    df["Domain_Affected"] = assign_keyword(df, VOCAB_DOMAIN, "Domain_Affected", device)
    df["Nearest_PTM"] = assign_keyword(df, VOCAB_PTM, "Nearest_PTM", device)
    df["Localization_Affected"] = assign_keyword(df, VOCAB_LOCALIZATION, "Localization_Affected", device)
    return df.reset_index(drop=True)


def common_metadata(args, proteins_of_interest):
    """Everything a loader of these checkpoints needs (same keys as train.py's checkpoints)."""
    return {
        'loc_mapping': vocab_mapping(VOCAB_LOCALIZATION),
        'domain_mapping': vocab_mapping(VOCAB_DOMAIN),
        'ptm_mapping': vocab_mapping(VOCAB_PTM),
        'use_graph': args.graphs is not None,
        'dropped_tokens': list(args.drop_tokens),
        'free_objective': args.free_objective,
        'mlm_prob': args.mlm_prob,
        'min_seq_id': args.min_seq_id,
        'proteins_of_interest': proteins_of_interest,
    }


def build_model(args, fit_loader, graph_store, esm_dim, vocab_size):
    """Fresh SenseBERT, optimizer and loss, with the standardization / reconstruction
    statistics and the class weight fit on `fit_loader` only (the fold's train split,
    or all the data for the final model)."""
    recon_mean, recon_std = compute_recon_stats(fit_loader)
    input_stats = compute_input_stats(fit_loader)
    graph_3d_mean, graph_3d_std = graph_3d_stats_for(fit_loader, graph_store)
    model = SenseBERT(
        esm_dim=esm_dim, total_vocab_size=vocab_size, use_blosum_init=True,
        recon_mean=recon_mean, recon_std=recon_std, **input_stats,
        use_graph=graph_store is not None, graph_3d_mean=graph_3d_mean, graph_3d_std=graph_3d_std,
        dropped_tokens=args.drop_tokens,
        free_objective=args.free_objective, mlm_prob=args.mlm_prob,
    )
    model.to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=0.01, eps=1e-3 * args.learning_rate
    )
    labels = fit_loader.dataset.effect_labels
    weight = (labels == 0).sum().item() / max((labels == 1).sum().item(), 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight]).to(args.device))
    return model, optimizer, criterion


def fold_weights_path(cv_path, fold_idx, is_gpcr):
    return os.path.join(cv_path, "weights", f"fold_{fold_idx}_best_model" + ("_GPCR_heldout" if is_gpcr else "") + ".pth")


def fold_metrics_path(cv_path, fold_idx):
    return os.path.join(cv_path, "metrics", f"fold{fold_idx}_metrics.json")


def save_args(output_path, args):
    with open(os.path.join(output_path, "args.json"), "w") as fh:
        json.dump({k: getattr(args, k) for k in TRAINING_ARGS if hasattr(args, k)}, fh, indent=2)


def write_folds_json(cv_path, df, folds, proteins_of_interest):
    """Full fold assignment (test AND validation proteins), so a run can be resumed with
    exactly the same split (scripts/cross_validate_resume.py)."""
    gpcr_folds = [f["fold"] for f in folds if f["holds_out_proteins_of_interest"]]
    with open(os.path.join(cv_path, "folds.json"), "w") as fh:
        json.dump({
            "gpcr_fold": gpcr_folds[0] if len(gpcr_folds) == 1 else gpcr_folds,
            "proteins_of_interest": proteins_of_interest,
            "folds": [{
                "fold": f["fold"],
                "holds_out_proteins_of_interest": f["holds_out_proteins_of_interest"],
                "proteins_of_interest_in_test": f["proteins_of_interest_in_test"],
                "n_train": int(len(f["train_idx"])), "n_valid": int(len(f["valid_idx"])), "n_test": int(len(f["test_idx"])),
                "test_proteins": sorted(df["Protein_ID"].iloc[f["test_idx"]].unique()),
                "valid_proteins": sorted(df["Protein_ID"].iloc[f["valid_idx"]].unique()),
            } for f in folds],
        }, fh, indent=2)
    return gpcr_folds


def train_fold(args, df, fold, train_loader, valid_loader, graph_store, esm_dim, vocab_size, cv_path, common_meta):
    """Trains one fold (checkpoint chosen on its validation split) and returns the model
    with the selected weights loaded, its criterion and the selected epoch."""
    fold_idx, is_gpcr = fold["fold"], fold["holds_out_proteins_of_interest"]
    # Statistics fit on THIS fold's train split only, never on its test split
    model, optimizer, criterion = build_model(args, train_loader, graph_store, esm_dim, vocab_size)
    weights_path = fold_weights_path(cv_path, fold_idx, is_gpcr)
    fold_meta = {**common_meta, 'cv_fold': fold_idx, 'num_folds': args.num_folds, 'cv_seed': args.seed,
                 'valid_size': args.valid_size, 'holds_out_proteins_of_interest': is_gpcr,
                 'proteins_of_interest_in_test': fold["proteins_of_interest_in_test"],
                 'test_proteins': sorted(df["Protein_ID"].iloc[fold["test_idx"]].unique())}

    best_epoch = train(
        model, train_loader, valid_loader, criterion, optimizer,
        device=args.device, num_epochs=args.cv_epochs, save_path=weights_path,
        threshold=args.threshold, metadata=fold_meta,
    )
    # train() only checkpoints every 5 epochs; guard against short runs leaving no file
    if not os.path.exists(weights_path):
        print(f"Aviso: no se generó checkpoint para el fold {fold_idx} (cv-epochs < 5?). Guardando pesos actuales.")
        best_epoch = args.cv_epochs
        torch.save({'state_dict': model.state_dict(), 'esm_dim': model.esm_dim(),
                    'vocab_size': model.total_vocab_size(), 'best_epoch': best_epoch, **fold_meta}, weights_path)

    load_fold_weights(model, weights_path, args.device)
    return model, criterion, best_epoch


def load_fold_weights(model, weights_path, device):
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint)
    model.to(device)
    return checkpoint


def evaluate_fold(model, test_loader, criterion, args, cv_path, fold_idx, is_gpcr, best_epoch):
    """Evaluates a fold's selected checkpoint on its test split ONCE and writes its
    figure, concepts and fold<k>_metrics.json (the marker of a finished fold).
    Returns (metrics row, (fpr, tpr, auc))."""
    tot_labels, tot_predic, test_bce, tot_probs, concepts = evaluate_model(
        model, test_loader, criterion, args.device, threshold=args.threshold
    )
    tot_labels, tot_predic, tot_probs = np.array(tot_labels), np.array(tot_predic), np.array(tot_probs)

    f1_per_class = f1_score(tot_labels, tot_predic, average=None, labels=[0, 1]) * 100
    f1_macro = f1_score(tot_labels, tot_predic, average='macro') * 100
    mcc = matthews_corrcoef(tot_labels, tot_predic)
    bal_acc = balanced_accuracy_score(tot_labels, tot_predic) * 100
    acc = (tot_labels == tot_predic).mean() * 100
    fpr, tpr, _ = roc_curve(tot_labels, tot_probs)
    roc_auc = auc(fpr, tpr)
    ap = average_precision_score(tot_labels, tot_probs)
    spearman, spearman_p = spearmanr(tot_probs, tot_labels)

    print(classification_report(tot_labels, tot_predic, labels=[0, 1], target_names=['Benign', 'Pathogenic']))
    print(f"Fold {fold_idx} -> Acc: {acc:.2f}% | Balanced Acc: {bal_acc:.2f}% | F1 macro: {f1_macro:.2f}% | AUC: {roc_auc:.4f} | AP: {ap:.4f} | MCC: {mcc:.4f}")

    cm = confusion_matrix(tot_labels, tot_predic, labels=[0, 1], normalize='true')
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, cmap='Blues', fmt='.2f',
                xticklabels=['Benign', 'Pathogenic'], yticklabels=['Benign', 'Pathogenic'])
    plt.xlabel('Predicted effect')
    plt.ylabel('Label')
    plt.title(f'Confusion Matrix - Fold {fold_idx}' + (' (GPCR fold)' if is_gpcr else ''))
    plt.savefig(os.path.join(cv_path, "figures", f"confusion_matrix_fold{fold_idx}.png"))
    plt.close()

    if concepts is not None:
        np.save(os.path.join(cv_path, "metrics", f"concepts_fold{fold_idx}.npy"), concepts)
        np.save(os.path.join(cv_path, "metrics", f"labels_fold{fold_idx}.npy"), tot_labels)

    # Validation metrics of the selected checkpoint (stored with it by utils.train;
    # NaN for checkpoints saved before they were)
    checkpoint = torch.load(fold_weights_path(cv_path, fold_idx, is_gpcr), map_location="cpu", weights_only=False)
    val = checkpoint.get("val_metrics", {}) if isinstance(checkpoint, dict) else {}

    row = {
        "Fold": fold_idx, "GPCR_fold": is_gpcr, "Best_Epoch": best_epoch, "N_Test": len(tot_labels),
        "Accuracy": acc, "Balanced_Accuracy": bal_acc, "F1_Benign": f1_per_class[0], "F1_Pathogenic": f1_per_class[1],
        "F1_Macro": f1_macro, "MCC": mcc, "AUC": roc_auc, "Average_Precision": ap,
        "Spearman": spearman, "Spearman_p": spearman_p, "Test_BCE": test_bce,
        "Val_AUPRC": val.get("auprc", np.nan), "Val_AUC": val.get("auc", np.nan),
        "Val_Spearman": val.get("spearman", np.nan), "Val_BCE": val.get("bce", np.nan),
    }
    print(f"Fold {fold_idx} validation (checkpoint of epoch {best_epoch}) -> AUPRC: {row['Val_AUPRC']:.4f} | "
          f"AUC: {row['Val_AUC']:.4f} | Spearman: {row['Val_Spearman']:.4f}")
    with open(fold_metrics_path(cv_path, fold_idx), "w") as fh:
        json.dump({k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}, fh, indent=2)
    return row, (fpr, tpr, roc_auc)


def summarize_cv(cv_path, fold_metrics, roc_curves, num_folds, gpcr_folds):
    """Per-fold table, mean +- std summary and mean ROC curve of the cross-validation."""
    metrics_df = pd.DataFrame(fold_metrics).sort_values("Fold")
    metrics_df.to_csv(os.path.join(cv_path, "metrics", "cv_fold_metrics.csv"), index=False)

    summary = metrics_df.drop(columns=["Fold", "GPCR_fold"]).apply(pd.to_numeric, errors="coerce").agg(['mean', 'std']).T
    summary.columns = ['Mean', 'Std']
    summary.to_csv(os.path.join(cv_path, "metrics", "cv_summary.csv"))

    print(f"\n{'=' * 60}\nCROSS-VALIDATION SUMMARY ({num_folds} folds; GPCR fold: {gpcr_folds})\n{'=' * 60}")
    print(summary.round(4))

    plt.figure(figsize=(6, 5))
    mean_fpr = np.linspace(0, 1, 200)
    tprs = []
    for fpr, tpr, _ in roc_curves:
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)
        plt.plot(fpr, tpr, alpha=0.3, lw=1)
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    std_tpr = np.std(tprs, axis=0)
    mean_auc, std_auc = summary.loc['AUC', 'Mean'], summary.loc['AUC', 'Std']
    plt.plot(mean_fpr, mean_tpr, color='darkorange', lw=2, label=f'Mean ROC (AUC = {mean_auc:.3f} +/- {std_auc:.3f})')
    plt.fill_between(mean_fpr, np.maximum(mean_tpr - std_tpr, 0), np.minimum(mean_tpr + std_tpr, 1), color='darkorange', alpha=0.2)
    plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{num_folds}-Fold Cross-Validation ROC')
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(cv_path, "figures", "cv_mean_roc_curve.png"))
    plt.close()
    return summary


def train_final_model(args, df, graph_store, esm_dim, vocab_size, output_path, common_meta, best_epochs, gpcr_folds):
    """FINAL model: 100% of the data, fixed number of epochs (no data is left for
    validation or test -- its expected performance is the cross-validation one)."""
    known = [e for e in best_epochs if e]
    if args.final_epochs:
        final_epochs = args.final_epochs
    elif known:
        final_epochs = int(np.median(known))
    else:
        raise SystemExit("The selected epoch of the folds is unknown (checkpoints from before it was stored): "
                         "pass --final-epochs.")
    print(f"\n{'=' * 60}\nFINAL MODEL on 100% of the data ({len(df)} mutations), {final_epochs} epochs"
          + ("" if args.final_epochs else f" (median CV checkpoint epoch of {known})") + f"\n{'=' * 60}")
    final_path = os.path.join(output_path, "final", "weights")
    os.makedirs(final_path, exist_ok=True)
    full_loader = build_loader(df, shuffle=True, graph_store=graph_store)
    model, optimizer, criterion = build_model(args, full_loader, graph_store, esm_dim, vocab_size)
    final_meta = {**common_meta, 'trained_on_all_data': True, 'final_epochs': final_epochs,
                  'cv_best_epochs': best_epochs, 'gpcr_fold': gpcr_folds}
    train_fixed_epochs(model, full_loader, criterion, optimizer, args.device, final_epochs,
                       os.path.join(final_path, "final_model.pth"), threshold=args.threshold, metadata=final_meta)
