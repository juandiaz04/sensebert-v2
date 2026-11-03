#!/usr/bin/env python3
"""
check_train_v1.py
===========================================================================
Smoke test of SenseBERT_v1 and scripts/train_v1.py on a small synthetic dataset
(no SapBERT, no MMseqs2, no network): trains a few epochs on CPU through
train_v1.run_split and checks that the outputs exist, that the model learns the
planted signal and that the checkpoint reloads with load_sensebert_v1 giving the
same predictions.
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

from sensebert.model import SenseBERT_v1, build_loader_v1, load_sensebert_v1, v1_vocab_sizes

spec = importlib.util.spec_from_file_location("train_v1", Path(__file__).resolve().parents[1] / "scripts" / "train_v1.py")
train_v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_v1)

AAS = "ARNDCQEGHILKMFPSTWYV"


def synthetic_df(n_proteins, per_protein, rng, esm_dim=32, window=21):
    num_loc, num_dom, num_ptm, _ = v1_vocab_sizes()
    rows = []
    for p in range(n_proteins):
        for _ in range(per_protein):
            score = rng.normal()
            effect = int(score + rng.normal(scale=0.7) < -0.3)  # planted signal: low ESM score -> pathogenic
            dist = rng.choice([np.inf, np.nan, float(rng.integers(0, 300))], p=[0.2, 0.1, 0.7])
            wt, mut = rng.choice(list(AAS), 2)
            rows.append({
                "Protein_ID": f"P{p:05d}", "Nomenclature": f"{wt}{rng.integers(1, 500)}{mut}", "Effect": effect,
                "Sequence_Window": "".join(rng.choice(list(AAS + "X"), window)),
                "esm_embedding": rng.normal(size=esm_dim).astype(np.float16), "esm_score_raw": score * 3 - 2,
                "Distance_to_Nearest_PTM": dist, "Domain_Affected": "Unknown", "Nearest_PTM": "Unknown",
                "Localization_Affected": "Unknown",
                "loc_idx": int(rng.integers(0, num_loc + 1)), "domain_idx": int(rng.integers(0, num_dom + 1)),
                "ptm_idx": int(rng.integers(0, num_ptm + 1)),
                "wt_idx": AAS.index(wt), "mut_idx": AAS.index(mut),
            })
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(0)
    train, valid, test = (synthetic_df(n, 20, rng) for n in (30, 8, 8))
    args = Namespace(device="cpu", num_epochs=8, learning_rate=1e-3, weight_decay=0.01, batch_size=64, patience=5,
                     min_delta=1e-4, decor_weight=0.3, grad_clip=1.0, d_model=32, nhead=4, num_layers=2, dropout=0.1,
                     no_slot_embedding=False, seed=0, trees=True)
    with tempfile.TemporaryDirectory() as out:
        metrics = train_v1.run_split(train, valid, test, args, out, {"seed": 0, "test_proteins": []})
        for f in ("weights/best_model.pth", "metrics.json", "history.csv", "test_predictions.csv",
                  "figures/ROC_curve.png", "figures/PR_curve.png", "explainability/tree_neuron_0.png"):
            assert os.path.exists(os.path.join(out, f)), f"missing output {f}"
        auroc = metrics["at_valid_threshold"]["auroc"]
        assert auroc > 0.7, f"the model did not learn the planted signal (test AUROC {auroc:.3f})"

        model, ckpt = load_sensebert_v1(os.path.join(out, "weights", "best_model.pth"))
        _, probs, _ = train_v1.predict(model, build_loader_v1(test, shuffle=False), "cpu")
        saved = pd.read_csv(os.path.join(out, "test_predictions.csv"))["sensebert_v1_score"].to_numpy()
        assert np.allclose(probs, saved, atol=1e-5), "reloaded checkpoint gives different predictions"
        assert abs(float(model.score_stats[0]) - train["esm_score_raw"].mean()) < 1e-4, "stats not from train split"
        print(json.dumps({k: round(v, 4) for k, v in metrics["at_valid_threshold"].items() if isinstance(v, float)}, indent=1))

    # Batch of one and the TFG-exact variant (no slot embedding)
    m = SenseBERT_v1(esm_dim=32, total_vocab_size=v1_vocab_sizes()[3], window_size=21, slot_embedding=False).eval()
    batch = next(iter(build_loader_v1(test.iloc[:1], shuffle=False, batch_size=1)))
    with torch.no_grad():
        logits, concepts = m(*train_v1.model_inputs(batch, "cpu"))
    assert logits.shape == (1, 1) and concepts.shape == (1, 5)
    print("All SenseBERT_v1 checks passed.")


if __name__ == "__main__":
    main()
