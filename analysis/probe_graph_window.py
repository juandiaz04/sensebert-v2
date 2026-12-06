#!/usr/bin/env python3
"""
probe_graph_window.py
===========================================================================
Linear probe, AFTER training a model with the residue graph (train.py --graphs):
does the trained GNN keep the information of the sequence window?

For every window offset -R..+R it trains a multinomial logistic regression that
predicts the amino acid at that offset from the GNN output, on TRAIN-split
mutations, and scores it on VALIDATION-split mutations (the same split training
used, rebuilt from the checkpoint's split parameters). Two representations:
  - center: the output vector of the mutated residue's node;
  - pooled: the mean over every node of the neighbourhood.
The reference is predicting the most frequent amino acid at that offset; "skill"
= (accuracy - reference) / (1 - reference): 0 = no information, 1 = perfect.

High skill at an offset -> the GNN output already carries the window residue there
(the window token is likely redundant); near 0 -> it does not. Pair it with
window_graph_coverage.py (is the residue even in the graph input?) and confirm
with the ablation (train.py --drop-tokens window), which is the definitive test.

Run it from the same directory as training (homology cluster cache), on the same
dataset pickle.

Usage:
```
python probe_graph_window.py --dataset dataset_final.pkl.gz --graphs protein_graphs/ \
    --weights results_graph/weights/best_model.pth --output probe_window.csv
```
"""

import argparse
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from sensebert.constants import AA_TO_IDX, SEQUENCE_WINDOW_RADIUS, PROTEINS_OF_INTEREST
from sensebert.model import SenseBERT, free_objective_of
from sensebert.protein_graph import load_graph_store, extract_neighborhood
from sensebert.utils import clean_null_values, find_balanced_protein_split


class NeighborhoodDataset(Dataset):
    """Only the residue graph of each mutation (what ResidueGraphEncoder consumes)."""

    def __init__(self, graph_store, protein_ids, positions, wt_idx):
        self.graph_store, self.protein_ids, self.positions, self.wt_idx = graph_store, protein_ids, positions, wt_idx

    def __len__(self):
        return len(self.protein_ids)

    def __getitem__(self, i):
        # Same defaults (hops, node cap, offset clip) as MutationEffectDataset in training
        return extract_neighborhood(self.graph_store.get(self.protein_ids[i]), self.positions[i], self.wt_idx[i])


def graph_outputs(model, rows, graph_store, device, batch_size=256):
    """GNN outputs for the mutations in `rows`: (center node [N, d], mean over nodes [N, d])."""
    dataset = NeighborhoodDataset(
        graph_store, rows["Protein_ID"].tolist(), rows["Residue_Position"].astype(int).tolist(),
        [AA_TO_IDX.get(str(n)[0], AA_TO_IDX["X"]) for n in rows["Nomenclature"]],
    )
    centers, pooled = [], []
    model.eval()
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            h = model.graph_encoder(batch, model.aa_embedding, model.aa_physical_features)
            mask = batch["node_mask"].float().unsqueeze(-1)
            centers.append(h[:, 0].cpu())
            pooled.append(((h * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu())
    return torch.cat(centers).numpy(), torch.cat(pooled).numpy()


def main():
    parser = argparse.ArgumentParser(description="Linear probe: is the sequence window recoverable from the trained GNN output?")
    parser.add_argument("--dataset", required=True, help="Same training pickle used for train.py")
    parser.add_argument("--graphs", required=True, help="Graph store directory (compute_protein_graph.py)")
    parser.add_argument("--weights", required=True, help="Checkpoint trained WITH --graphs")
    parser.add_argument("--output", default="probe_window.csv")
    parser.add_argument("--max-train", type=int, default=20000, help="Train-split mutations used to fit each probe (default: 20000)")
    parser.add_argument("--max-eval", type=int, default=10000, help="Validation-split mutations used to score each probe (default: 10000)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # --- Model (only its graph encoder is used) ---
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=False)
    meta = checkpoint if isinstance(checkpoint, dict) and "state_dict" in checkpoint else {}
    state_dict = checkpoint["state_dict"] if meta else checkpoint
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    if not any(k.startswith("graph_encoder.") for k in state_dict):
        print("❌ This checkpoint was trained without the residue graph (train.py --graphs): nothing to probe.")
        sys.exit(1)
    model = SenseBERT(
        esm_dim=state_dict["esm_projection.0.weight"].shape[1],
        total_vocab_size=state_dict["global_tokenizer.weight"].shape[0],
        use_graph=True,
        free_objective=free_objective_of(state_dict),
    )
    model.load_state_dict(state_dict)
    model.to(args.device)

    # --- Same train / validation split as training ---
    df = pd.read_pickle(args.dataset) if args.dataset.endswith((".pkl", ".gz")) else pd.read_csv(args.dataset)
    df = clean_null_values(df)
    train_idx, valid_idx, _, _ = find_balanced_protein_split(
        df, protein_col="Protein_ID", label_col="Effect",
        test_size=meta.get("test_size", 0.2), valid_size=meta.get("valid_size", 0.1),
        min_seq_id=meta.get("min_seq_id", 0.3),
        proteins_of_interest=meta.get("proteins_of_interest", list(PROTEINS_OF_INTEREST)),
    )
    rng = np.random.default_rng(args.seed)
    train_idx = rng.choice(train_idx, size=min(args.max_train, len(train_idx)), replace=False)
    valid_idx = rng.choice(valid_idx, size=min(args.max_eval, len(valid_idx)), replace=False)
    train_rows, valid_rows = df.iloc[train_idx], df.iloc[valid_idx]

    R = SEQUENCE_WINDOW_RADIUS
    windows_tr = train_rows["Sequence_Window"].tolist()
    windows_va = valid_rows["Sequence_Window"].tolist()
    if any(len(w) != 2 * R + 1 for w in windows_tr + windows_va):
        print(f"❌ Sequence_Window is not {2 * R + 1} residues long: regenerate the dataset with the current create_dataset.py.")
        sys.exit(1)

    graph_store = load_graph_store(args.graphs)
    print(f"Computing GNN outputs for {len(train_rows)} train + {len(valid_rows)} validation mutations...")
    feats_tr = dict(zip(("center", "pooled"), graph_outputs(model, train_rows, graph_store, args.device)))
    feats_va = dict(zip(("center", "pooled"), graph_outputs(model, valid_rows, graph_store, args.device)))

    # --- One probe per offset and representation ---
    results = []
    for offset in range(-R, R + 1):
        y_tr = np.array([w[R + offset] for w in windows_tr])
        y_va = np.array([w[R + offset] for w in windows_va])
        keep_tr, keep_va = y_tr != "X", y_va != "X"  # padding beyond the sequence ends is not a residue
        if len(set(y_tr[keep_tr])) < 2 or keep_va.sum() == 0:
            continue
        majority = pd.Series(y_tr[keep_tr]).mode()[0]
        reference = float((y_va[keep_va] == majority).mean())
        row = {"offset": offset, "reference_acc": reference, "n_eval": int(keep_va.sum())}
        for name in ("center", "pooled"):
            scaler = StandardScaler().fit(feats_tr[name][keep_tr])
            clf = LogisticRegression(max_iter=1000)
            clf.fit(scaler.transform(feats_tr[name][keep_tr]), y_tr[keep_tr])
            acc = float(clf.score(scaler.transform(feats_va[name][keep_va]), y_va[keep_va]))
            row[f"{name}_acc"] = acc
            row[f"{name}_skill"] = (acc - reference) / (1 - reference) if reference < 1 else np.nan
        results.append(row)
        print(f"  offset {offset:+3d}: reference {reference:.3f} | center {row['center_acc']:.3f} "
              f"(skill {row['center_skill']:.2f}) | pooled {row['pooled_acc']:.3f} (skill {row['pooled_skill']:.2f})")

    out = pd.DataFrame(results)
    out.to_csv(args.output, index=False)
    no_center = out[out["offset"] != 0]
    print(f"\nMean skill over the window (excluding the mutated residue): "
          f"center {no_center['center_skill'].mean():.2f} | pooled {no_center['pooled_skill'].mean():.2f}")
    print("(offset 0 is a sanity check: the mutated residue's own amino acid should be recovered almost perfectly)")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
