#!/usr/bin/env python3
"""
filter_eve_variants.py
===========================================================================
Collects the EVE variants with a definitive ClinVar label (benign = 0,
pathogenic = 1) from a directory of per-gene EVE CSV files into one CSV.
Usage:
```
python analysis/filter_eve_variants.py --input-dir <EVE_VARIANT_FILES_DIR> --output <OUTPUT_CSV>
```
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def map_clinvar_effect(label: str):
    if not isinstance(label, str):
        return np.nan
    
    # Excluir explícitamente etiquetas no concluyentes o conflictivas
    ambiguous_terms = [
        'uncertain significance', 
        'conflicting', 
        'not provided', 
        'no interpretation'
    ]
    lbl = label.lower()
    if any(term in lbl for term in ambiguous_terms):
        return np.nan

    # Patogénicas (1)
    if 'pathogenic' in lbl:
        return 1
    
    # Benignas (0)
    if 'benign' in lbl:
        return 0
    
    # Etiquetas que solo son 'risk factor', 'drug response', 'other', 'affects', etc.
    return np.nan

def main():
    parser = argparse.ArgumentParser(description="Collect EVE variants with a definitive ClinVar label into one CSV.")
    parser.add_argument("--input-dir", required=True, help="Directory with one EVE CSV per gene (<GENE>_HUMAN.csv)")
    parser.add_argument("--output", required=True, help="Output CSV")
    args = parser.parse_args()

    INPUT_DIR = Path(args.input_dir)
    OUTPUT_FILE = Path(args.output)

    dfs = []

    for file_path in INPUT_DIR.glob('*.csv'):
        df = pd.read_csv(file_path, engine='c', low_memory=False)

        # Asegurar que existan ambas columnas necesarias
        if 'ClinVar_ClinicalSignificance' not in df.columns or 'EVE_scores_ASM' not in df.columns:
            continue

        # Filtrar primero nulos obvios para acelerar el procesamiento
        mask = df['ClinVar_ClinicalSignificance'].notna() & df['EVE_scores_ASM'].notna()
        filtered = df.loc[mask].copy()

        if filtered.empty:
            continue

        # Asignar la etiqueta binaria (0, 1 o NaN)
        filtered['Effect'] = filtered['ClinVar_ClinicalSignificance'].map(map_clinvar_effect)

        # Conservar únicamente variantes con asignación binaria definitiva (0 o 1)
        filtered = filtered.dropna(subset=['Effect'])
        filtered['Effect'] = filtered['Effect'].astype(int)

        filtered = filtered[["wt_aa", "position", "mt_aa", "EVE_scores_ASM", "Effect"]]
        # removesuffix quita el SUFIJO "_HUMAN" (stem ya no lleva ".csv"); rstrip quitaba cualquier
        # combinación final de esos caracteres (p. ej. "HTR2A_HUMAN" -> "HTR2")
        filtered["Protein_ID"] = file_path.stem.removesuffix("_HUMAN")
        if not filtered.empty:
            dfs.append(filtered)

    if dfs:
        final_df = pd.concat(dfs, ignore_index=True)
        final_df.to_csv(OUTPUT_FILE, index=False)
        print(f"Total variantes consolidadas: {len(final_df)}")
        print(final_df['Effect'].value_counts())


if __name__ == "__main__":
    main()
