#!/usr/bin/env python3
"""
check_train_v1.py
===========================================================================
Smoke test of SenseBERT_v1 and scripts/train_v1.py on a small synthetic dataset
(no SapBERT, no MMseqs2 -- a synthetic cluster cache is used --, no network), on CPU:
  - single split (train_v1.run_split): outputs exist, the model learns the planted
    signal, the checkpoint reloads (load_sensebert_v1) with the same predictions and
    the input statistics come from the train split;
  - cross-validation + final model (train_v1.run_cross_validation): one fold per
    weights file, the proteins of interest held out together in exactly one fold whose
    weights carry the _GPCR_heldout suffix, and the final model trained on all the data.
Usage:
```
python analysis/check_train_v1.py
```
"""
import importlib.util
import json
import os
import tempfile
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sensebert.constants import PROTEINS_OF_INTEREST
from sensebert.model import SenseBERT_v1, build_loader_v1, load_sensebert_v1, v1_vocab_sizes

spec = importlib.util.spec_from_file_location("train_v1", Path(__file__).resolve().parents[1] / "scripts" / "train_v1.py")
train_v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_v1)

AAS = "ARNDCQEGHILKMFPSTWYV"


def synthetic_df(protein_ids, per_protein, rng, esm_dim=32, window=21):
    num_loc, num_dom, num_ptm, _ = v1_vocab_sizes()
    rows = []
    for pid in protein_ids:
        for _ in range(per_protein):
            score = rng.normal()
            effect = int(score + rng.normal(scale=0.7) < -0.3)  # planted signal: low ESM score -> pathogenic
            dist = rng.choice([np.inf, np.nan, float(rng.integers(0, 300))], p=[0.2, 0.1, 0.7])
            wt, mut = rng.choice(list(AAS), 2)
            rows.append({
                "Protein_ID": pid, "Nomenclature": f"{wt}{rng.integers(1, 500)}{mut}", "Effect": effect,
                "Sequence_Window": "".join(rng.choice(list(AAS + "X"), window)),
                "esm_embedding": rng.normal(size=esm_dim).astype(np.float16), "esm_score_raw": score * 3 - 2,
                "Distance_to_Nearest_PTM": dist, "Domain_Affected": "Unknown", "Nearest_PTM": "Unknown",
                "Localization_Affected": "Unknown",
                "loc_idx": int(rng.integers(0, num_loc + 1)), "domain_idx": int(rng.integers(0, num_dom + 1)),
                "ptm_idx": int(rng.integers(0, num_ptm + 1)),
                "wt_idx": AAS.index(wt), "mut_idx": AAS.index(mut),
            })
    return pd.DataFrame(rows)


def make_args(**kw):
    base = dict(device="cpu", num_epochs=8, learning_rate=1e-3, weight_decay=0.01, batch_size=64, patience=5,
                min_delta=1e-4, decor_weight=0.3, grad_clip=1.0, d_model=32, nhead=4, num_layers=2, dropout=0.1,
                no_slot_embedding=False, seed=0, trees=True, cv=3, cv_epochs=6, final_epochs=None, skip_final=False,
                min_seq_id=0.3, valid_size=0.1, cluster_cache=None)
    base.update(kw)
    return Namespace(**base)


def check_single_split(rng):
    train, valid, test = (synthetic_df([f"P{n}{i:04d}" for i in range(k)], 20, rng) for n, k in (("A", 30), ("B", 8), ("C", 8)))
    args = make_args()
    with tempfile.TemporaryDirectory() as out:
        weights = os.path.join(out, "weights", "best_model.pth")
        result = train_v1.run_split(train, valid, test, args, out, {"seed": 0, "test_proteins": []}, args.num_epochs, weights)
        for f in ("weights/best_model.pth", "metrics.json", "history.csv", "test_predictions.csv",
                  "figures/ROC_curve.png", "figures/PR_curve.png", "explainability/tree_neuron_0.png"):
            assert os.path.exists(os.path.join(out, f)), f"missing output {f}"
        auroc = result["test"]["at_valid_threshold"]["auroc"]
        assert auroc > 0.7, f"the model did not learn the planted signal (test AUROC {auroc:.3f})"

        model, _ = load_sensebert_v1(weights)
        _, probs, _ = train_v1.predict(model, build_loader_v1(test, shuffle=False), "cpu")
        saved = pd.read_csv(os.path.join(out, "test_predictions.csv"))["sensebert_v1_score"].to_numpy()
        assert np.allclose(probs, saved, atol=1e-5), "reloaded checkpoint gives different predictions"
        assert abs(float(model.score_stats[0]) - train["esm_score_raw"].mean()) < 1e-4, "stats not from train split"
    print(f"OK  single split (test AUROC {auroc:.3f}, best epoch {result['best_epoch']})")


def check_cross_validation(rng):
    others = [f"Q{i:05d}" for i in range(45)]
    df = synthetic_df(list(PROTEINS_OF_INTEREST) + others, 20, rng)
    with tempfile.TemporaryDirectory() as out:
        # Synthetic homology clusters: FSHR and TSHR in one cluster (as at 30% identity),
        # ADRB2 in another, the rest in clusters of 3
        clusters = {pid: pid for pid in df["Protein_ID"].unique()}
        clusters[PROTEINS_OF_INTEREST[1]] = PROTEINS_OF_INTEREST[0]
        for i, pid in enumerate(others):
            clusters[pid] = others[i - i % 3]
        cache = os.path.join(out, "clusters.csv")
        pd.DataFrame({"Protein_ID": list(clusters), "Cluster_ID": list(clusters.values())}).to_csv(cache, index=False)

        args = make_args(cluster_cache=cache, trees=False)
        train_v1.run_cross_validation(df, args, out, list(PROTEINS_OF_INTEREST))

        weights = sorted(os.listdir(os.path.join(out, "cross_validation", "weights")))
        assert len(weights) == args.cv, weights
        gpcr = [w for w in weights if w.endswith("_GPCR_heldout.pth")]
        assert len(gpcr) == 1, f"expected exactly one GPCR fold, got {gpcr}"
        folds = json.load(open(os.path.join(out, "cross_validation", "folds.json")))
        gpcr_fold = folds["gpcr_fold"]
        assert gpcr[0] == f"fold_{gpcr_fold}_best_model_GPCR_heldout.pth"
        held_out = next(f for f in folds["folds"] if f["fold"] == gpcr_fold)["test_proteins"]
        assert set(PROTEINS_OF_INTEREST) <= set(held_out), "proteins of interest not all held out in the GPCR fold"
        ckpt = torch.load(os.path.join(out, "cross_validation", "weights", gpcr[0]), weights_only=False)
        assert ckpt["holds_out_proteins_of_interest"] and ckpt["cv_fold"] == gpcr_fold
        per_fold = pd.read_csv(os.path.join(out, "cross_validation", "cv_metrics_per_fold.csv"))
        assert per_fold["gpcr_fold"].sum() == 1

        final_model, final_ckpt = load_sensebert_v1(os.path.join(out, "final", "weights", "final_model.pth"))
        assert final_ckpt["trained_on_all_data"]
        assert final_ckpt["final_epochs"] == max(1, int(np.median(final_ckpt["cv_best_epochs"])))
        assert abs(float(final_model.score_stats[0]) - df["esm_score_raw"].mean()) < 1e-4, "final stats not from all data"
    print(f"OK  cross-validation: GPCR fold = {gpcr_fold}, weights {weights}; final model "
          f"{final_ckpt['final_epochs']} epochs, threshold {final_ckpt['threshold']:.3f}")


def main():
    rng = np.random.default_rng(0)
    check_single_split(rng)
    check_cross_validation(rng)

    # Batch of one and the TFG-exact variant (no slot embedding)
    m = SenseBERT_v1(esm_dim=32, total_vocab_size=v1_vocab_sizes()[3], window_size=21, slot_embedding=False).eval()
    batch = next(iter(build_loader_v1(synthetic_df(["X1"], 1, rng), shuffle=False, batch_size=1)))
    with torch.no_grad():
        logits, concepts = m(*train_v1.model_inputs(batch, "cpu"))
    assert logits.shape == (1, 1) and concepts.shape == (1, 5)
    print("All SenseBERT_v1 checks passed.")


if __name__ == "__main__":
    main()
