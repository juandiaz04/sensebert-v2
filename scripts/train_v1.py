#!/usr/bin/env python3
"""
train_v1.py
===========================================================================
Training of SenseBERT V1 (model.SenseBERT_v1: ESM projection + categorical and amino
acid embeddings + Transformer encoder + 5 concept neurons + binary head; no residue
graph, no 3D features), the beta of the tfg_juan_diaz repository, WITHOUT the problems
of its original train.py / utils_v2.py that leaked information into the evaluation
or reported metrics that did not correspond to unseen data:

  1. Checkpoint selected on the TEST set (train(model, train_loader, test_loader)) ->
     train / validation / test: the checkpoint (early stopping) and the decision
     threshold are chosen on VALIDATION; the test set is evaluated exactly once.
  2. Split grouped only by Protein_ID -> grouped by MMseqs2 homology cluster
     (--min-seq-id, 30% by default): no homolog straddles two splits.
  3. Only P23945 forced into test, not its homologs (TSHR, LHCGR...) -> the whole
     homology cluster of every --proteins-of-interest protein goes to test.
  4. Split chosen for a 40% benign test set and rewarding the largest one -> test and
     validation keep the benign/pathogenic proportion of the whole dataset, so
     validation-based choices transfer to test and AUPRC is comparable between them.
  5. ESM score standardized over the whole dataset (test included) and the 999 PTM
     distance sentinel -> numeric inputs standardized with TRAIN statistics only
     (stored in the checkpoint), distance as log1p + "no PTM"/"unknown" flags.
  6. "Doubtful predictions" penalty (distorts probability calibration) -> removed;
     the concept decorrelation penalty is kept, on normalized concepts.
  7. Cross-validation: same test-set checkpoint selection, no class weighting and the
     device reset inside the loop -> nested validation per fold, same loss as training,
     metrics summarized as mean +- sd over folds.
  8. Threshold tuned on the test set (valid.py) -> tuned on validation, then applied to test.
  9. Metrics: threshold-free (AUROC, AUPRC with its prevalence baseline, Spearman, Brier,
     unweighted BCE) plus thresholded ones at 0.5 and at the validation threshold
     (F1 per class, macro-F1, MCC, balanced accuracy, confusion matrix).

Two modes:
  - Single split (--cv 0, default): train / validation / test, as described above.
    Weights: <output>/weights/best_model.pth.
  - Cross-validation + final model (--cv K):
      1. K folds of homology clusters (utils.cross_validation_folds, shared with the V2
         cross_validate.py), with every protein of interest (FSHR, TSHR, ADRB2) held
         out together in ONE fold, the "GPCR fold". Up to --cv-epochs epochs per fold
         with early stopping on the fold validation. Weights:
         <output>/cross_validation/weights/fold_<k>_best_model.pth, with the suffix
         _GPCR_heldout on the GPCR fold (also in cross_validation/folds.json, the
         metrics tables and the checkpoint).
      2. Final model on 100% of the data for --final-epochs epochs (default: median
         best epoch of the folds) -- no validation or test is left, so its expected
         performance is the cross-validation one; its decision threshold is the median
         of the folds' validation thresholds. Weights: <output>/final/weights/final_model.pth.

Datasets of both pipelines are accepted (tfg_juan_diaz create_dataset.py or
scripts/create_dataset.py of this repository). Required columns: Protein_ID,
Nomenclature, Effect, Sequence_Window, esm_embedding, esm_score_raw,
Distance_to_Nearest_PTM, Nearest_PTM, Domain_Affected, Localization_Affected, Phenotypes.

Usage:
```
python scripts/train_v1.py --input dataset.pkl --output results_v1/ --device cuda
python scripts/train_v1.py --input dataset.pkl --output results_v1_cv/ --device cuda --cv 5 \
    --cv-epochs 100 [--final-epochs 40]
```
"""

import argparse
import copy
import json
import os
import random
import sys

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
    average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    matthews_corrcoef, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.tree import DecisionTreeRegressor, plot_tree

from sensebert.constants import PROTEINS_OF_INTEREST, VOCAB_DOMAIN, VOCAB_LOCALIZATION, VOCAB_PTM
from sensebert.model import SenseBERT_v1, build_loader_v1, v1_input_stats, v1_vocab_sizes
from sensebert.utils import (
    assign_keyword, clean_null_values, cross_validation_folds, encode_categorical_columns,
    find_balanced_protein_split,
)

REQUIRED_COLUMNS = ["Protein_ID", "Nomenclature", "Effect", "Sequence_Window", "esm_embedding", "esm_score_raw",
                    "Distance_to_Nearest_PTM", "Nearest_PTM", "Domain_Affected", "Localization_Affected", "Phenotypes"]
ESM1V_DIM = 1280


# -----------------------------------------------------------------------------
# Training and evaluation
# -----------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def model_inputs(batch, device):
    keys = ["esm_repr", "esm_score", "ptm_type", "loc_label", "domain_label", "wt_aa", "mut_aa",
            "distance_to_ptm", "sequence_window"]
    return [batch[k].to(device) for k in keys]


def decorrelation_penalty(concepts):
    """Mean squared off-diagonal CORRELATION between concept neurons in the batch.
    Correlation (not covariance) cannot be lowered by shrinking the activations."""
    if concepts.shape[0] < 2:
        return concepts.new_zeros(())
    z = (concepts - concepts.mean(0)) / (concepts.std(0) + 1e-6)
    corr = z.t() @ z / (concepts.shape[0] - 1)
    off_diag = corr - torch.diag(torch.diag(corr))
    return (off_diag ** 2).sum() / (corr.numel() - corr.shape[0])


def train_one_epoch(model, loader, criterion, optimizer, device, decor_weight, grad_clip):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        targets = batch["effect_label"].to(device).float().unsqueeze(1)
        optimizer.zero_grad()
        logits, concepts = model(*model_inputs(batch, device))
        loss = criterion(logits, targets) + decor_weight * decorrelation_penalty(concepts)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item() * targets.size(0)
        n += targets.size(0)
    return total / max(n, 1)


@torch.no_grad()
def predict(model, loader, device):
    """(labels, probabilities, concepts) as numpy arrays, in loader order."""
    model.eval()
    labels, probs, concepts = [], [], []
    for batch in loader:
        logits, conc = model(*model_inputs(batch, device))
        labels.append(batch["effect_label"].numpy().reshape(-1))
        probs.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
        concepts.append(conc.cpu().numpy())
    return np.concatenate(labels), np.concatenate(probs), np.concatenate(concepts)


def choose_threshold(labels, probs):
    """Threshold maximizing macro-F1 (both classes count equally), chosen on VALIDATION."""
    candidates = np.unique(np.quantile(probs, np.linspace(0.01, 0.99, 199)))
    scores = [f1_score(labels, probs >= t, average="macro", zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def compute_metrics(labels, probs, threshold):
    labels = labels.astype(int)
    eps = 1e-7
    p = np.clip(probs, eps, 1 - eps)
    out = {
        "n": int(len(labels)),
        "prevalence_pathogenic": float(labels.mean()),  # = AUPRC of a random classifier
        "auroc": float(roc_auc_score(labels, probs)),
        "auprc": float(average_precision_score(labels, probs)),
        "spearman": float(spearmanr(probs, labels).correlation),
        "bce_unweighted": float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))),
        "brier": float(brier_score_loss(labels, probs)),
        "threshold": float(threshold),
    }
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    f1_per_class = f1_score(labels, preds, labels=[0, 1], average=None, zero_division=0)
    out.update({
        "f1_benign": float(f1_per_class[0]),
        "f1_pathogenic": float(f1_per_class[1]),
        "macro_f1": float(f1_per_class.mean()),
        "mcc": float(matthews_corrcoef(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "precision_pathogenic": float(precision_score(labels, preds, zero_division=0)),
        "recall_pathogenic": float(recall_score(labels, preds, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    })
    return out


def fit(model, train_loader, valid_loader, criterion, optimizer, device, args, num_epochs, log_prefix=""):
    """Trains up to `num_epochs` epochs with early stopping on validation AUPRC (evaluated
    every epoch). Returns the best state_dict, its epoch and the per-epoch history."""
    best_state, best_epoch, best_auprc, waited = None, -1, -np.inf, 0
    history = []
    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, args.decor_weight, args.grad_clip)
        labels, probs, _ = predict(model, valid_loader, device)
        val = compute_metrics(labels, probs, 0.5)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_auprc": val["auprc"],
                        "val_auroc": val["auroc"], "val_spearman": val["spearman"],
                        "val_bce_unweighted": val["bce_unweighted"]})
        improved = val["auprc"] > best_auprc + args.min_delta
        if improved:
            best_auprc, best_epoch, waited = val["auprc"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
        print(f"{log_prefix}Epoch {epoch:3d} | train loss {train_loss:.4f} | val AUPRC {val['auprc']:.4f} "
              f"| val AUROC {val['auroc']:.4f} | val Spearman {val['spearman']:.4f} | val BCE {val['bce_unweighted']:.4f}"
              + ("  *" if improved else ""))
        if waited >= args.patience:
            print(f"{log_prefix}Early stopping: no validation AUPRC improvement in {args.patience} epochs.")
            break
    return best_state, best_epoch, pd.DataFrame(history)


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------
def save_plots(labels, probs, threshold, history, out_dir, tag=""):
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    fpr, tpr, _ = roc_curve(labels, probs)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, lw=2, label=f"AUROC = {roc_auc_score(labels, probs):.3f}")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curve (test)")
    plt.legend(loc="lower right"); plt.savefig(os.path.join(fig_dir, f"ROC_curve{tag}.png"), bbox_inches="tight"); plt.close()

    precision, recall, _ = precision_recall_curve(labels, probs)
    plt.figure(figsize=(6, 4))
    plt.plot(recall, precision, lw=2, label=f"AUPRC = {average_precision_score(labels, probs):.3f}")
    plt.axhline(labels.mean(), ls="--", color="grey", label=f"Random = {labels.mean():.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.ylim(0, 1.05); plt.title("Precision-recall curve (test)")
    plt.legend(loc="lower left"); plt.savefig(os.path.join(fig_dir, f"PR_curve{tag}.png"), bbox_inches="tight"); plt.close()

    for name, t in (("0.5", 0.5), ("valthr", threshold)):
        cm = confusion_matrix(labels.astype(int), (probs >= t).astype(int), labels=[0, 1], normalize="true")
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, cmap="Blues", fmt=".2f", xticklabels=["Benign", "Pathogenic"],
                    yticklabels=["Benign", "Pathogenic"])
        plt.xlabel(f"Predicted effect (threshold {t:.3f})"); plt.ylabel("Label"); plt.title("Confusion matrix (test)")
        plt.savefig(os.path.join(fig_dir, f"confusion_matrix_{name}{tag}.png"), bbox_inches="tight"); plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(history["epoch"], history["train_loss"], label="Train loss (weighted BCE + penalty)")
    plt.plot(history["epoch"], history["val_bce_unweighted"], label="Validation BCE (unweighted)")
    plt.plot(history["epoch"], history["val_auprc"], label="Validation AUPRC")
    plt.xlabel("Epoch"); plt.legend(); plt.title("Training history")
    plt.savefig(os.path.join(fig_dir, f"training_history{tag}.png"), bbox_inches="tight"); plt.close()


def save_explainability_trees(test_df, concepts, out_dir, tag=""):
    """Depth-3 regression tree per concept neuron on interpretable test-set features,
    with the features taken from the SAME rows as the concepts."""
    exp_dir = os.path.join(out_dir, "explainability")
    os.makedirs(exp_dir, exist_ok=True)
    dist = pd.to_numeric(test_df["Distance_to_Nearest_PTM"], errors="coerce")
    X = pd.DataFrame({
        "esm_score_raw": test_df["esm_score_raw"].to_numpy(),
        "log1p_dist_to_ptm": np.log1p(dist.where(np.isfinite(dist)).clip(lower=0)).fillna(-1).to_numpy(),
        "no_ptm": np.isinf(dist).astype(int).to_numpy(),
    })
    cats = pd.get_dummies(test_df[["Domain_Affected", "Nearest_PTM", "Localization_Affected"]].astype(str),
                          prefix=["Domain", "PTM", "Loc"]).reset_index(drop=True)
    aas = pd.get_dummies(pd.DataFrame({"WT": test_df["Nomenclature"].str[0], "Mut": test_df["Nomenclature"].str[-1]}),
                         prefix=["WT", "Mut"]).reset_index(drop=True)
    X = pd.concat([X, cats, aas], axis=1).astype(float)
    for i in range(concepts.shape[1]):
        tree = DecisionTreeRegressor(max_depth=3, random_state=42).fit(X, concepts[:, i])
        plt.figure(figsize=(22, 10))
        plot_tree(tree, feature_names=list(X.columns), filled=True, rounded=True, fontsize=11)
        plt.title(f"Decision tree for concept neuron {i} (R² = {tree.score(X, concepts[:, i]):.2f})", fontsize=20)
        plt.savefig(os.path.join(exp_dir, f"tree_neuron_{i}{tag}.png"), bbox_inches="tight")
        plt.close()


def new_model(train_df, args):
    """Fresh SenseBERT_v1 (statistics fit on `train_df` only), its config, optimizer and loss."""
    _, _, _, vocab_size = v1_vocab_sizes()
    config = {
        "esm_dim": int(np.asarray(train_df["esm_embedding"].iloc[0]).shape[0]),
        "total_vocab_size": vocab_size,
        "window_size": int(len(train_df["Sequence_Window"].iloc[0])),
        "d_model": args.d_model, "nhead": args.nhead, "num_layers": args.num_layers,
        "dropout": args.dropout, "slot_embedding": not args.no_slot_embedding,
    }
    model = SenseBERT_v1(**config, **v1_input_stats(train_df)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    n_benign, n_pathogenic = int((train_df["Effect"] == 0).sum()), int((train_df["Effect"] == 1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_benign / max(n_pathogenic, 1)], device=args.device))
    return model, config, optimizer, criterion


VOCAB_META = {"localization": VOCAB_LOCALIZATION, "domain": VOCAB_DOMAIN, "ptm": VOCAB_PTM}


def run_split(train_df, valid_df, test_df, args, out_dir, split_meta, num_epochs, weights_path, tag="", log_prefix=""):
    """Trains on train (up to `num_epochs`, early stopping on valid), selects checkpoint and
    threshold on valid, evaluates test once. Returns {"test": metrics, "best_epoch", "threshold"}."""
    set_seed(args.seed)
    device = args.device
    os.makedirs(os.path.dirname(weights_path), exist_ok=True)

    train_loader = build_loader_v1(train_df, shuffle=True, batch_size=args.batch_size)
    valid_loader = build_loader_v1(valid_df, shuffle=False, batch_size=args.batch_size)
    test_loader = build_loader_v1(test_df, shuffle=False, batch_size=args.batch_size)

    model, config, optimizer, criterion = new_model(train_df, args)  # train-only statistics
    best_state, best_epoch, history = fit(model, train_loader, valid_loader, criterion, optimizer, device, args,
                                          num_epochs, log_prefix)
    history.to_csv(os.path.join(out_dir, f"history{tag}.csv"), index=False)
    model.load_state_dict(best_state)

    # Decision threshold from VALIDATION, never from test
    val_labels, val_probs, _ = predict(model, valid_loader, device)
    threshold = choose_threshold(val_labels, val_probs)
    valid_metrics = compute_metrics(val_labels, val_probs, threshold)

    # Test: evaluated exactly once, with the selected checkpoint and threshold
    test_labels, test_probs, test_concepts = predict(model, test_loader, device)
    test_metrics = {"at_0.5": compute_metrics(test_labels, test_probs, 0.5),
                    "at_valid_threshold": compute_metrics(test_labels, test_probs, threshold)}

    torch.save({"state_dict": model.state_dict(), "config": config, "best_epoch": best_epoch,
                "threshold": threshold, "vocab": VOCAB_META, **split_meta}, weights_path)

    preds = test_df[["Protein_ID", "Nomenclature", "Effect"]].copy()
    preds["sensebert_v1_score"] = test_probs
    preds["sensebert_v1_pred"] = (test_probs >= threshold).astype(int)
    preds["vector_conceptos"] = list(test_concepts)
    preds.to_pickle(os.path.join(out_dir, f"test_predictions{tag}.pkl"))
    preds.drop(columns="vector_conceptos").to_csv(os.path.join(out_dir, f"test_predictions{tag}.csv"), index=False)

    with open(os.path.join(out_dir, f"metrics{tag}.json"), "w") as fh:
        json.dump({"best_epoch": best_epoch, "split": {k: v for k, v in split_meta.items() if k != "test_proteins"},
                   "valid": valid_metrics, "test": test_metrics}, fh, indent=2)
    save_plots(test_labels, test_probs, threshold, history, out_dir, tag)
    if args.trees:
        save_explainability_trees(test_df.reset_index(drop=True), test_concepts, out_dir, tag)

    m = test_metrics["at_valid_threshold"]
    print(f"{log_prefix}TEST (checkpoint of epoch {best_epoch}, threshold {threshold:.3f} from validation): "
          f"AUROC {m['auroc']:.4f} | AUPRC {m['auprc']:.4f} (random {m['prevalence_pathogenic']:.3f}) | "
          f"Spearman {m['spearman']:.4f} | macro-F1 {m['macro_f1']:.4f} | F1 benign {m['f1_benign']:.4f} | "
          f"F1 pathogenic {m['f1_pathogenic']:.4f} | MCC {m['mcc']:.4f}")
    return {"test": test_metrics, "valid": valid_metrics, "best_epoch": best_epoch, "threshold": threshold}


def train_final(df, args, num_epochs, threshold, weights_path, extra_meta):
    """Final model on 100% of the data: fixed number of epochs (no data is left for early
    stopping), statistics fit on all of it, threshold taken from cross-validation."""
    set_seed(args.seed)
    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
    loader = build_loader_v1(df, shuffle=True, batch_size=args.batch_size)
    model, config, optimizer, criterion = new_model(df, args)
    for epoch in range(1, num_epochs + 1):
        loss = train_one_epoch(model, loader, criterion, optimizer, args.device, args.decor_weight, args.grad_clip)
        print(f"[final] Epoch {epoch:3d}/{num_epochs} | train loss {loss:.4f}")
    torch.save({"state_dict": model.state_dict(), "config": config, "threshold": threshold, "vocab": VOCAB_META,
                "trained_on_all_data": True, "final_epochs": num_epochs, **extra_meta}, weights_path)
    print(f"Final model saved to {weights_path}")


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def load_dataset(path, device):
    df = pd.read_pickle(path) if path.endswith((".pkl", ".gz")) else pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"The dataset lacks the columns {missing}")
    df = clean_null_values(df).reset_index(drop=True)

    esm_dim = np.asarray(df["esm_embedding"].iloc[0]).shape[0]
    if esm_dim != ESM1V_DIM:
        print(f"⚠️ ESM embeddings have {esm_dim} dimensions (ESM-1v gives {ESM1V_DIM}): they were reduced by the "
              "PCA of the TFG create_dataset.py, fitted on the WHOLE dataset (test included). It is unsupervised, "
              "so no label leaks, but it is transductive; regenerate the dataset with scripts/create_dataset.py "
              "(full embeddings) to remove it completely.")
    window_lengths = df["Sequence_Window"].str.len().unique()
    if len(window_lengths) != 1:
        sys.exit(f"Sequence windows of different lengths: {sorted(window_lengths)}")

    # SapBERT maps the free-text UniProt annotations to the fixed constants.py vocabularies
    # (unsupervised, no labels involved; same mapping for every row)
    df["Domain_Affected"] = assign_keyword(df, VOCAB_DOMAIN, "Domain_Affected", device)
    df["Nearest_PTM"] = assign_keyword(df, VOCAB_PTM, "Nearest_PTM", device)
    df["Localization_Affected"] = assign_keyword(df, VOCAB_LOCALIZATION, "Localization_Affected", device)
    encode_categorical_columns(df)
    return df


def describe(name, part):
    print(f"  {name}: {len(part)} rows, {part['Protein_ID'].nunique()} proteins, "
          f"benign {(part['Effect'] == 0).mean():.1%}")


def make_output_dir(base):
    base = base.rstrip("/\\")
    out, i = base, 0
    while os.path.exists(out):
        i += 1
        out = f"{base}_{i}"
    os.makedirs(out)
    return out


def run_cross_validation(df, args, out_dir, proteins_of_interest):
    """K folds (GPCR fold included), then the final model on 100% of the data."""
    cv_dir = os.path.join(out_dir, "cross_validation")
    os.makedirs(cv_dir, exist_ok=True)
    folds = cross_validation_folds(df, num_folds=args.cv, min_seq_id=args.min_seq_id, valid_size=args.valid_size,
                                   random_state=args.seed, proteins_of_interest=proteins_of_interest,
                                   cluster_cache_path=args.cluster_cache)
    gpcr_folds = [f["fold"] for f in folds if f["holds_out_proteins_of_interest"]]
    with open(os.path.join(cv_dir, "folds.json"), "w") as fh:
        json.dump({"gpcr_fold": gpcr_folds[0] if len(gpcr_folds) == 1 else gpcr_folds,
                   "proteins_of_interest": proteins_of_interest,
                   "folds": [{"fold": f["fold"], "holds_out_proteins_of_interest": f["holds_out_proteins_of_interest"],
                              "proteins_of_interest_in_test": f["proteins_of_interest_in_test"],
                              "n_train": int(len(f["train_idx"])), "n_valid": int(len(f["valid_idx"])),
                              "n_test": int(len(f["test_idx"])),
                              "test_proteins": sorted(df["Protein_ID"].iloc[f["test_idx"]].unique())} for f in folds]},
                  fh, indent=2)
    print(f"GPCR fold (proteins of interest held out of train): {gpcr_folds}")

    rows, best_epochs, thresholds = [], [], []
    for f in folds:
        fold, is_gpcr = f["fold"], f["holds_out_proteins_of_interest"]
        print(f"\n{'=' * 60}\nFOLD {fold}/{args.cv}" + ("  (GPCR fold: proteins of interest held out)" if is_gpcr else "")
              + f"\n{'=' * 60}")
        parts = [df.iloc[f[k]].reset_index(drop=True) for k in ("train_idx", "valid_idx", "test_idx")]
        for name, part in zip(("train", "valid", "test"), parts):
            describe(name, part)
        split_meta = {"min_seq_id": args.min_seq_id, "cv_folds": args.cv, "cv_fold": fold, "seed": args.seed,
                      "valid_size": args.valid_size, "holds_out_proteins_of_interest": is_gpcr,
                      "proteins_of_interest_in_test": f["proteins_of_interest_in_test"],
                      "test_proteins": sorted(parts[2]["Protein_ID"].unique())}
        weights_path = os.path.join(cv_dir, "weights",
                                    f"fold_{fold}_best_model" + ("_GPCR_heldout" if is_gpcr else "") + ".pth")
        result = run_split(*parts, args, cv_dir, split_meta, args.cv_epochs, weights_path,
                           tag=f"_fold{fold}", log_prefix=f"[fold {fold}] ")
        best_epochs.append(result["best_epoch"])
        thresholds.append(result["threshold"])
        rows.append({"fold": fold, "gpcr_fold": is_gpcr, "best_epoch": result["best_epoch"],
                     **result["test"]["at_valid_threshold"],
                     **{f"{k}@0.5": v for k, v in result["test"]["at_0.5"].items()
                        if k in ("f1_benign", "f1_pathogenic", "macro_f1", "mcc", "balanced_accuracy")},
                     # Validation of the selected checkpoint (same split that chose it)
                     **{f"val_{k}": result["valid"][k] for k in ("auprc", "auroc", "spearman", "bce_unweighted")}})

    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(os.path.join(cv_dir, "cv_metrics_per_fold.csv"), index=False)
    numeric = per_fold.drop(columns=["fold", "gpcr_fold", "threshold", "n", "tn", "fp", "fn", "tp"])
    summary = pd.DataFrame({"mean": numeric.mean(), "sd": numeric.std(ddof=1)})
    summary.to_csv(os.path.join(cv_dir, "cv_metrics_summary.csv"))
    print(f"\nCross-validation (test folds, mean ± sd; GPCR fold: {gpcr_folds}):")
    for metric, row in summary.iterrows():
        print(f"  {metric:28s} {row['mean']:.4f} ± {row['sd']:.4f}")

    if args.skip_final:
        return
    final_epochs = args.final_epochs or max(1, int(np.median(best_epochs)))
    final_threshold = float(np.median(thresholds))
    print(f"\n{'=' * 60}\nFINAL MODEL on 100% of the data ({len(df)} mutations), {final_epochs} epochs"
          + ("" if args.final_epochs else f" (median best epoch of the folds: {best_epochs})")
          + f", threshold {final_threshold:.3f} (median of the folds' validation thresholds)\n{'=' * 60}")
    train_final(df, args, final_epochs, final_threshold, os.path.join(out_dir, "final", "weights", "final_model.pth"),
                {"cv_best_epochs": best_epochs, "cv_thresholds": thresholds, "gpcr_fold": gpcr_folds,
                 "min_seq_id": args.min_seq_id, "proteins_of_interest": proteins_of_interest, "seed": args.seed})


def main():
    parser = argparse.ArgumentParser(description="Train SenseBERT V1 (no residue graph) with a leakage-free evaluation")
    parser.add_argument("-i", "--input", required=True, help="Dataset pickle (TFG or this repository's create_dataset.py)")
    parser.add_argument("-o", "--output", required=True, help="Output directory (a _1, _2... suffix is added if it exists)")
    parser.add_argument("-d", "--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("-n", "--num-epochs", type=int, default=100, help="Single-split mode: maximum epochs (early stopping usually ends sooner)")
    parser.add_argument("--cv", type=int, default=0, help="K-fold cross-validation over homology clusters + final model on 100%% of the data, instead of a single split (0 = off)")
    parser.add_argument("--cv-epochs", type=int, default=100, help="Cross-validation: maximum epochs per fold (early stopping on the fold validation)")
    parser.add_argument("--final-epochs", type=int, default=None, help="Cross-validation: epochs of the final model on 100%% of the data (default: median best epoch of the folds)")
    parser.add_argument("--skip-final", action="store_true", help="Cross-validation only, no final model")
    parser.add_argument("-lr", "--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=15, help="Epochs without validation AUPRC improvement before stopping")
    parser.add_argument("--min-delta", type=float, default=1e-4, help="Minimum AUPRC gain that counts as improvement")
    parser.add_argument("--decor-weight", type=float, default=0.3, help="Weight of the concept decorrelation penalty")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clipping (0 = off)")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--no-slot-embedding", action="store_true", help="Reproduce the TFG model exactly (no per-token position embedding)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Single-split mode: fraction of the data in test")
    parser.add_argument("--valid-size", type=float, default=0.1, help="Fraction of the WHOLE dataset used as validation (in each fold with --cv)")
    parser.add_argument("--min-seq-id", type=float, default=0.3, help="MMseqs2 identity for the homology clusters (0-1)")
    parser.add_argument("--cluster-cache", default=None, help="CSV cache of the homology clusters (default: protein_clusters_id<NN>.csv in the working directory)")
    parser.add_argument("--proteins-of-interest", nargs="+", default=None, help=f"Held out, with their homologs, in test (single split) or together in one fold (--cv) (default: {PROTEINS_OF_INTEREST})")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", action="store_true", help="Also save the explainability tree of every concept neuron")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = make_output_dir(args.output)
    with open(os.path.join(out_dir, "args.json"), "w") as fh:
        json.dump(vars(args), fh, indent=2)

    df = load_dataset(args.input, args.device)
    benign_prop = float((df["Effect"] == 0).mean())
    print(f"Dataset: {len(df)} mutations, {df['Protein_ID'].nunique()} proteins, benign {benign_prop:.1%}")
    proteins_of_interest = args.proteins_of_interest or list(PROTEINS_OF_INTEREST)

    if args.cv:
        run_cross_validation(df, args, out_dir, proteins_of_interest)
        return

    # Single split. Test and validation keep the dataset's benign proportion (target_benign_prop)
    train_idx, valid_idx, test_idx, _ = find_balanced_protein_split(
        df, test_size=args.test_size, valid_size=args.valid_size, random_state=args.seed,
        target_benign_prop=benign_prop, min_benign_prop=0.0, min_seq_id=args.min_seq_id,
        proteins_of_interest=proteins_of_interest, cluster_cache_path=args.cluster_cache,
    )
    parts = [df.iloc[idx].reset_index(drop=True) for idx in (train_idx, valid_idx, test_idx)]
    for name, part in zip(("train", "valid", "test"), parts):
        describe(name, part)
    split_meta = {"min_seq_id": args.min_seq_id, "test_size": args.test_size, "valid_size": args.valid_size,
                  "proteins_of_interest": proteins_of_interest, "seed": args.seed,
                  "test_proteins": sorted(parts[2]["Protein_ID"].unique())}
    run_split(*parts, args, out_dir, split_meta, args.num_epochs, os.path.join(out_dir, "weights", "best_model.pth"))


if __name__ == "__main__":
    main()
