#!/usr/bin/env python3
"""
split_dataset.py
===========================================================================
Prepara el dataset exactamente como lo hace train.py, pero sin entrenar:
  1. Limpieza de nulos (utils.clean_null_values).
  2. Mapeo con SapBERT de Domain_Affected, Nearest_PTM y Localization_Affected
     a los vocabularios de constants.py (utils.assign_keyword).
  3. Índices fijos de las categorías (utils.encode_categorical_columns:
     loc_idx, domain_idx, ptm_idx, wt_idx, mut_idx, phenotype_idx).
  4. Split train / validación / test agrupado por homología
     (utils.find_balanced_protein_split, la misma función que usa train.py).
Guarda los tres conjuntos ya mapeados y muestra sus estadísticas: clases,
proteínas, mutaciones por proteína y el conteo de las clases del mapeo de
SapBERT sobre el dataset completo.

Ningún paso posterior a la limpieza elimina filas, así que con los mismos
parámetros (--test-size, --valid-size, --min-seq-id, --proteins-of-interest,
--seed) el split es idéntico al que produce train.py sobre el mismo pickle.
Ejecútalo desde el mismo directorio que train.py (caché de grupos de homología).
"""

import argparse
import pandas as pd
import torch

from sensebert.constants import VOCAB_DOMAIN, VOCAB_PTM, VOCAB_LOCALIZATION
from sensebert.utils import (
    find_balanced_protein_split, clean_null_values, assign_keyword, encode_categorical_columns,
    idx_to_vocab_word, vocab_mapping,
)

# Columnas mapeadas por SapBERT, con su vocabulario de constants.py
MAPPED_COLUMNS = [
    ("Domain_Affected", VOCAB_DOMAIN),
    ("Nearest_PTM", VOCAB_PTM),
    ("Localization_Affected", VOCAB_LOCALIZATION),
]


def get_mutations_per_protein_stats(df: pd.DataFrame, prot_col: str):
    counts = df[prot_col].value_counts()
    mean_val = counts.mean() if not counts.empty else 0.0
    std_val = counts.std(ddof=1) if len(counts) > 1 else 0.0
    return mean_val, std_val


def split_and_evaluate(
    df: pd.DataFrame,
    test_size: float = 0.20,
    valid_size: float = 0.10,
    random_state: int = 42,
    n_splits: int = 500,
    target_benign_prop: float = 0.4,
    min_benign_prop: float = 0.25,
    min_test_size: int = 2500,
    proteins_of_interest=None,
    min_seq_id: float = 0.3,
):
    # Detectar la columna de la proteína (UniProt ID / Entry / Gene)
    possible_prot_cols = ["uniprot_id", "protein_id", "entry", "uniprot", "gene", "protein"]
    prot_col = next((c for c in df.columns if c.lower() in possible_prot_cols), None)

    # Detectar la columna de la etiqueta patogénica (Effect)
    possible_target_cols = ["effect", "target", "label", "pathogenic", "pathogenicity"]
    target_col = next((c for c in df.columns if c.lower() in possible_target_cols), None)

    if not prot_col:
        raise ValueError(
            f"No se detectó columna de proteína. Columnas disponibles: {list(df.columns)}"
        )
    if not target_col:
        raise ValueError(
            f"No se detectó columna de efecto/etiqueta. Columnas disponibles: {list(df.columns)}"
        )

    # Misma búsqueda de split balanceado por proteína que usa create_balanced_dataset
    train_idx, valid_idx, test_idx, best_seed = find_balanced_protein_split(
        df,
        protein_col=prot_col,
        label_col=target_col,
        n_splits=n_splits,
        test_size=test_size,
        valid_size=valid_size,
        random_state=random_state,
        target_benign_prop=target_benign_prop,
        min_benign_prop=min_benign_prop,
        min_test_size=min_test_size,
        proteins_of_interest=proteins_of_interest,
        min_seq_id=min_seq_id,
    )

    df_train = df.iloc[train_idx].copy().reset_index(drop=True)
    df_valid = df.iloc[valid_idx].copy().reset_index(drop=True)
    df_test = df.iloc[test_idx].copy().reset_index(drop=True)

    # Cálculo de media y desviación típica de mutaciones por proteína
    total_mean, total_std = get_mutations_per_protein_stats(df, prot_col)
    train_mean, train_std = get_mutations_per_protein_stats(df_train, prot_col)
    valid_mean, valid_std = get_mutations_per_protein_stats(df_valid, prot_col)
    test_mean, test_std = get_mutations_per_protein_stats(df_test, prot_col)

    # Cálculo de estadísticas
    stats = {
        "total_benign": (df[target_col] == 0).sum(),
        "total_pathogenic": (df[target_col] == 1).sum(),
        "total_unique_proteins": df[prot_col].nunique(),
        "total_mut_mean": total_mean,
        "total_mut_std": total_std,
        "train_benign": (df_train[target_col] == 0).sum(),
        "train_pathogenic": (df_train[target_col] == 1).sum(),
        "train_unique_proteins": df_train[prot_col].nunique(),
        "train_mut_mean": train_mean,
        "train_mut_std": train_std,
        "valid_benign": (df_valid[target_col] == 0).sum(),
        "valid_pathogenic": (df_valid[target_col] == 1).sum(),
        "valid_unique_proteins": df_valid[prot_col].nunique(),
        "valid_mut_mean": valid_mean,
        "valid_mut_std": valid_std,
        "test_benign": (df_test[target_col] == 0).sum(),
        "test_pathogenic": (df_test[target_col] == 1).sum(),
        "test_unique_proteins": df_test[prot_col].nunique(),
        "test_mut_mean": test_mean,
        "test_mut_std": test_std,
        "best_seed": best_seed,
    }

    # Comprobación de integridad: que no haya solapamiento de proteínas entre ningún par de conjuntos
    parts = {"Train": set(df_train[prot_col]), "Valid": set(df_valid[prot_col]), "Test": set(df_test[prot_col])}
    for a, b in (("Train", "Valid"), ("Train", "Test"), ("Valid", "Test")):
        overlap = parts[a] & parts[b]
        if overlap:
            print(f"ALERTA: Existen {len(overlap)} proteínas compartidas entre {a} y {b}.")
        else:
            print(f"Verificación de integridad: CERO solapamiento de proteínas entre {a} y {b}.")

    return df_train, df_valid, df_test, stats


def main():
    parser = argparse.ArgumentParser(description="Split dataset by protein groups")
    parser.add_argument("--input-pickle", required=True, help="Ruta al archivo .pkl de entrada")
    parser.add_argument("--output-train", default="train_data.pkl", help="Ruta de guardado para train.pkl")
    parser.add_argument("--output-valid", default="valid_data.pkl", help="Ruta de guardado para valid.pkl")
    parser.add_argument("--output-test", default="test_data.pkl", help="Ruta de guardado para test.pkl")
    parser.add_argument("--test-size", type=float, default=0.20, help="Proporción para el test set (default: 0.20)")
    parser.add_argument("--valid-size", type=float, default=0.10, help="Proporción para el validation set (default: 0.10, igual que train.py)")
    parser.add_argument("--seed", type=int, default=42, help="Semilla base aleatoria (default: 42)")
    parser.add_argument("--n-splits", type=int, default=500, help="Número de seeds a probar buscando el split más balanceado (default: 500, igual que create_balanced_dataset)")
    parser.add_argument("--target-benign-prop", type=float, default=0.4, help="Proporción de benignos deseada en test (default: 0.4)")
    parser.add_argument("--min-benign-prop", type=float, default=0.25, help="Proporción mínima aceptable de benignos en test (default: 0.25)")
    parser.add_argument("--min-test-size", type=int, default=2500, help="Tamaño mínimo preferido del test set (default: 2500)")
    parser.add_argument("--proteins-of-interest", nargs="*", default=None, help="Proteínas cuyos grupos de homología van siempre al test set (default: constants.PROTEINS_OF_INTEREST, igual que train.py)")
    parser.add_argument("--min-seq-id", type=float, default=0.3, help="Identidad de secuencia mínima (0-1) para agrupar proteínas homólogas en el mismo lado del split (default: 0.3 = 30%%, igual que train.py)")
    parser.add_argument("--skip-clean", action="store_true", help="No aplicar utils.clean_null_values antes de buscar el split (úsalo solo si tu pickle no tiene el esquema de columnas de train.py)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"], help="Dispositivo para SapBERT")
    args = parser.parse_args()

    print(f">>> Cargando archivo: {args.input_pickle}")
    # Ruta, no un archivo abierto: pandas deduce la compresión (.pkl.gz...) por la extensión
    data = pd.read_pickle(args.input_pickle)

    if not isinstance(data, pd.DataFrame):
        df = pd.DataFrame(data)
    else:
        df = data

    if not args.skip_clean:
        # Misma limpieza de nulos que train.py aplica antes de buscar el split. Sin esto,
        # GroupShuffleSplit puede ver un conjunto de proteínas/filas distinto al que verá
        # train.py con el mismo pickle, y el split "ganador" no coincide entre ambos scripts.
        n_before = len(df)
        df = clean_null_values(df)
        print(f">>> Limpieza de nulos (igual que train.py): {n_before:,} -> {len(df):,} filas")
    else:
        print(">>> --skip-clean activo: buscando el split sobre el pickle sin limpiar nulos")

    # Mismo mapeo con SapBERT y mismos índices que train.py (no eliminan filas)
    print(">>> Mapeo de categorías con SapBERT (igual que train.py)")
    for col, vocab in MAPPED_COLUMNS:
        df[col] = assign_keyword(df, vocab, col, args.device)
    encode_categorical_columns(df)

    df_train, df_valid, df_test, stats = split_and_evaluate(
        df, test_size=args.test_size, valid_size=args.valid_size, random_state=args.seed,
        n_splits=args.n_splits,
        target_benign_prop=args.target_benign_prop,
        min_benign_prop=args.min_benign_prop,
        min_test_size=args.min_test_size,
        proteins_of_interest=args.proteins_of_interest,
        min_seq_id=args.min_seq_id,
    )

    # Mostrar estadísticas solicitadas
    print("\n" + "=" * 60)
    print("                 ESTADÍSTICAS DEL PARTICIONADO")
    print("=" * 60)
    print(f"  - Seed ganador (offset sobre --seed) : {stats['best_seed']}")
    print("TOTAL DATASET:")
    print(f"  - Mutaciones BENIGNAS   (Effect=0): {stats['total_benign']:,}")
    print(f"  - Mutaciones PATOGÉNICAS (Effect=1): {stats['total_pathogenic']:,}")
    print(f"  - Proteínas ÚNICAS                 : {stats['total_unique_proteins']:,}")
    print(f"  - Mutaciones / proteína (Mean ± SD): {stats['total_mut_mean']:.3f} ± {stats['total_mut_std']:.3f}")
    print(f"  - Total mutaciones                 : {len(df):,}")
    print("=" * 60)
    print("RESULTADOS DE LOS LLM DE MAPEO:")
    print("Conteo de clases de dominio:")
    print(idx_to_vocab_word(df["domain_idx"], vocab_mapping(VOCAB_DOMAIN), "domain_idx").value_counts())
    print("Conteo de clases de PTM/feature:")
    print(idx_to_vocab_word(df["ptm_idx"], vocab_mapping(VOCAB_PTM), "ptm_idx").value_counts())
    print("Conteo de clases de localización subcelular:")
    print(idx_to_vocab_word(df["loc_idx"], vocab_mapping(VOCAB_LOCALIZATION), "loc_idx").value_counts())
    print("TRAIN SET:")
    print(f"  - Mutaciones BENIGNAS   (Effect=0): {stats['train_benign']:,}")
    print(f"  - Mutaciones PATOGÉNICAS (Effect=1): {stats['train_pathogenic']:,}")
    print(f"  - Proteínas ÚNICAS                 : {stats['train_unique_proteins']:,}")
    print(f"  - Mutaciones / proteína (Mean ± SD): {stats['train_mut_mean']:.3f} ± {stats['train_mut_std']:.3f}")
    print(f"  - Total mutaciones                 : {len(df_train):,}")
    print("-" * 60)
    print("VALIDATION SET:")
    print(f"  - Mutaciones BENIGNAS   (Effect=0): {stats['valid_benign']:,}")
    print(f"  - Mutaciones PATOGÉNICAS (Effect=1): {stats['valid_pathogenic']:,}")
    print(f"  - Proteínas ÚNICAS                 : {stats['valid_unique_proteins']:,}")
    print(f"  - Mutaciones / proteína (Mean ± SD): {stats['valid_mut_mean']:.3f} ± {stats['valid_mut_std']:.3f}")
    print(f"  - Total mutaciones                 : {len(df_valid):,}")
    print("-" * 60)
    print("TEST SET:")
    print(f"  - Mutaciones BENIGNAS   (Effect=0): {stats['test_benign']:,}")
    print(f"  - Mutaciones PATOGÉNICAS (Effect=1): {stats['test_pathogenic']:,}")
    print(f"  - Proteínas ÚNICAS                 : {stats['test_unique_proteins']:,}")
    print(f"  - Mutaciones / proteína (Mean ± SD): {stats['test_mut_mean']:.3f} ± {stats['test_mut_std']:.3f}")
    print(f"  - Total mutaciones                 : {len(df_test):,}")
    print("=" * 60)

    # Guardar subsets particionados (ya mapeados); to_pickle comprime si la ruta acaba en .gz
    df_train.to_pickle(args.output_train)
    df_valid.to_pickle(args.output_valid)
    df_test.to_pickle(args.output_test)

    print(f"\n>>> Archivos guardados correctamente en:\n  - {args.output_train}\n  - {args.output_valid}\n  - {args.output_test}")

    counts = df["Protein_ID"].value_counts()
    print(counts.describe())
    print("\nTop 5 proteínas con más mutaciones:")
    print(counts.head(5))

if __name__ == "__main__":
    main()