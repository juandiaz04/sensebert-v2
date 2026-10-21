#!/usr/bin/env python3
"""
vocab_mapping_counts.py
===========================================================================
How the UniProt free-text annotations are distributed over the constants.py
vocabularies after the SapBERT mapping (utils.assign_keyword), i.e. exactly what
train.py feeds the model: which domain / PTM / localization classes are well
represented, rare or empty.

For each column it prints (and saves) the count and percentage of every vocabulary
class, including classes with zero rows, plus the most frequent original UniProt
texts that ended up in each class -- useful to spot texts forced into a class
they do not belong to.

Usage:
```
python vocab_mapping_counts.py --dataset dataset_final.pkl.gz --output vocab_counts.csv
```
"""

import argparse

import pandas as pd
import torch

from sensebert.constants import VOCAB_DOMAIN, VOCAB_PTM, VOCAB_LOCALIZATION
from sensebert.utils import assign_keyword, clean_null_values

COLUMNS = [("Domain_Affected", VOCAB_DOMAIN), ("Nearest_PTM", VOCAB_PTM), ("Localization_Affected", VOCAB_LOCALIZATION)]


def main():
    parser = argparse.ArgumentParser(description="Class distribution of the SapBERT vocabulary mapping")
    parser.add_argument("--dataset", required=True, help="Training pickle (same one train.py uses)")
    parser.add_argument("--output", default="vocab_counts.csv", help="CSV with the counts per column and class")
    parser.add_argument("--examples", type=int, default=3, help="Most frequent original texts shown per class (default: 3)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
    args = parser.parse_args()

    df = pd.read_pickle(args.dataset)  # path: pandas infers .gz compression
    df = clean_null_values(df)  # same rows and "Unknown" filling as train.py

    rows = []
    for col, vocab in COLUMNS:
        original = df[col].copy()
        mapped = assign_keyword(df, vocab, col, args.device)
        counts = mapped.value_counts().reindex(vocab, fill_value=0)  # every class, also empty ones

        print(f"\n{'=' * 70}\n{col}  ({len(df)} rows)\n{'=' * 70}")
        for word in vocab:
            n = int(counts[word])
            texts = original[mapped == word].value_counts().head(args.examples)
            examples = "; ".join(f"{t[:45]} ({c})" for t, c in texts.items())
            print(f"  {word:28s} {n:7d}  {100 * n / len(df):5.1f} %   {examples}")
            rows.append({"column": col, "class": word, "n": n, "pct": round(100 * n / len(df), 2),
                         "top_original_texts": examples})
        empty = [w for w in vocab if counts[w] == 0]
        if empty:
            print(f"  -> classes with NO rows: {empty}")

    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
