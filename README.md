# SenseBERT

**Giving Sense to Missense: An Explainable AI Pipeline for Predicting Functional Mutations in 7TMD Receptors**

SenseBERT is a supervised classification model for _missense_ mutations. It uses ESM as a structural base for transfer learning, and enriches its representations with features that describe the cellular, functional and physicochemical context of each mutation.

SenseBERT outperforms most state-of-the-art models at binary classification of benign vs. pathogenic missense mutations in 7TMD receptors. Its concept layer also supports unsupervised classification of mutations by functional effect.

## Model versions

**V1:** Trains on information about the mutated amino acid, such as the domain and secondary structure around the mutation site and its post-translational modifications. It goes further than purely sequence-based models, but it is only fine-tuned on binary classification. If multi-class classification is run with V1 weights, the results will mostly reflect the pathogenicity of the mutation.

Source code can be found in 'https://medal.ctb.upm.es/internal/gitlab/jdiaz/tfg_juan_diaz.git'

**V2 (beta):** Adds a GNN layer (`ResidueGraphEncoder` in `sensebert/model.py`) that processes a graph of the protein's most stable complex. Each amino acid is a node carrying UniProt annotations (sites, PTM chemical type, topology) and 3D structural features (closeness, betweenness, salt bridges, interfaces with other residues or ligands, and AlphaFold pLDDT), along with its distance to the mutated residue in contact hops.

An edge connects every pair of residues whose side-chain centers of mass are ≤ 5 Å apart (CA for glycine), plus every pair of sequence neighbours (i, i+1). For each mutation, the model looks at the residues within 2 contact hops of the mutated one, closest first, up to 48 nodes. These values are set in `sensebert/constants.json`.

V2 has a mixed layer whose neurons specialize in two tasks: binary classification and multi-class classification.

## Citation

When published:

- Giving Sense to Missense: An Explainable AI Pipeline for Predicting Functional Mutations in 7TMD Receptors (2026, ACS-MS).
- Análisis estructural y funcional del receptor de la hormona foliculoestimulante (FSHR): impacto de variantes genéticas y modificaciones postraduccionales en la interacción con FSH y en la señalización celular (2026, Archivo Digital UPM).

## Installation

The environment is defined in `environment.yml` (conda env `sense-env`, Python 3.11):

```bash
conda env create -f environment.yml
conda activate sense-env
```

This also installs the `sensebert/` package in editable mode (`pip install -e .`), which the scripts and notebooks import from. If you already have the environment, run `pip install -e .` once from the repository root.

| Package | Purpose |
|---|---|
| numpy, pandas, scipy | Data handling, statistics (Spearman, Mahalanobis) |
| scikit-learn | Scaling, metrics, splits, decision-tree explainability |
| networkx | Residue contact graphs (3D centralities, graph with functional features) |
| matplotlib, seaborn | Training/validation plots |
| tqdm, requests | Progress bars; UniProt / RCSB / AlphaFold DB / EBI APIs |
| biopython | PDB parsing |
| mmseqs2 (bioconda) | Homology clustering for the train/valid/test split |
| torch 2.5.1 (CUDA 12.1, pip) | Model training and inference |
| transformers (<4.50), huggingface_hub (<1.0) | SapBERT vocabulary mapping, zero-shot classification |
| fair-esm | ESM-1v embeddings and scores |

PyTorch is installed from the official pip wheels, not the conda `pytorch` channel.

## Pretrained weights

| Version | Protein graph | Weights |
|---|---|---|
| V1 | No | [Download]() |
| V2 (beta) | No | [Download]() |
| V2 (beta) | Yes | [Download]() |

Pass the downloaded `.pth` file with `--weights` to the validation and inference scripts. For the V2 weights with protein graph, `validation/valid_binary.py` also needs a graph store (`--graphs`, see step 4 of [Dataset generation](#dataset-generation)).

**External (not in the environment):**

- FoldX 5 binary (academic license, https://foldxsuite.crg.eu/), passed with `--foldx-bin` to `scripts/foldx_features.py`.
- ESM-1v weights (`esm1v_t33_650M_UR90S_1`), passed with `--model-location` to `scripts/create_dataset.py` (and `--esm_model` to the inference scripts). You can pass either a local `.pt` file or the model name; with the name, fair-esm downloads the weights and caches them on first use.

## File tree

```bash
.
├── sensebert/                     # Library code, imported by every script
│   ├── model.py                   # SenseBERT architecture
│   ├── utils.py                   # Dataset, splits, training and evaluation loops
│   ├── constants.py / constants.json
│   ├── protein_graph.py           # Residue graph construction and graph store (V2)
│   ├── ptm_graph_features.py      # PTM proximity features on the contact graph
│   ├── create_dataset.py          # UniProt / structure / ESM helpers (CLI: scripts/create_dataset.py)
│   ├── foldx_features.py          # FoldX helpers (CLI: scripts/foldx_features.py)
│   ├── predict.py                 # Inference helpers (CLI: scripts/predict.py)
│   └── http_cache.py              # Shared disk cache of every download (SENSEBERT_CACHE)
├── scripts/                       # Pipeline entry points
│   ├── create_dataset.py          # Step 1: UniProt data collection, 3D features, ESM embeddings
│   ├── foldx_features.py          # Step 2: FoldX stability/binding ddG features
│   ├── compute_feature_graph.py   # Step 3: graph-based fucntional proximity features
│   ├── compute_protein_graph.py   # Step 4: residue graph store for V2
│   ├── split.py                   # Optional: builds and inspects the train/valid/test split without training
│   ├── train.py                   # Training
│   ├── cross_validate.py          # K-fold cross-validation
│   ├── cross_validate_resume.py   # Finishes an interrupted cross-validation run
│   ├── train_v1.py                # SenseBERT V1 (no graph): single split or K-fold + final model
│   ├── predict.py                 # Inference for a single mutation
│   └── predict_full_protein.py    # Inference for every possible missense mutation in a protein
├── validation/
│   ├── valid_binary.py            # Binary classification validation
│   ├── valid_cluster.py           # Functional validation of concept clusters
│   └── contingence_tables.py      # Contingency tables for cluster validation
├── analysis/                      # One-off checks and exploratory tools
│   ├── foldx_reproducibility_check.py # Checks for absence of bias between
│   ├── stability_added_value.py
│   ├── probe_graph_window.py
│   ├── vocab_mapping_counts.py
│   ├── refresh_3d_columns.py
│   ├── filter_eve_variants.py
│   └── ontology_keyword_expansion.py
├── notebooks/
│   ├── clustering_concepts.ipynb  # Multi-class unsupervised classification (clustering)
│   ├── benchmarking.ipynb
│   └── visualize_protein_graph.ipynb
├── data/                          # Small reference files (keywords, ontology, split statistics)
├── architecture/                  # Model diagrams
├── environment.yml
└── pyproject.toml
```

All commands below are run from the repository root.

## Dataset generation

The dataset is built in four steps. Every step resumes where it left off: progress is saved as it goes, and proteins that are already processed are skipped on a re-run.

Every download (UniProt, EBI Proteins API, PDBe, RCSB, AlphaFold DB) goes through a shared disk cache (`sensebert/http_cache.py`), so each structure and UniProt entry is downloaded once and reused by every step, run and dataset. The cache lives in `~/.cache/sensebert` unless the `SENSEBERT_CACHE` environment variable points elsewhere (`SENSEBERT_CACHE=off` disables it). Only successful answers and definitive "not found" answers are stored; network errors, timeouts and rate-limit answers are retried on the next run. Delete the folder, or one host subfolder such as `rest.uniprot.org/`, to download fresh data.

```bash
export SENSEBERT_CACHE=/mnt/Pandora/juand/sensebert_cache
```

**1. Base dataset** (`scripts/create_dataset.py`)

```bash
python scripts/create_dataset.py --initial-protein <UNIPROT_ID> --model-location <ESM_MODEL> \
    --dms-input partitions/ --dms-output dataset.pkl \
    [--offset-idx <OFFSET>] [--mutation-col <MUTATION_COLUMN>] [--skip-collection]
```

This step builds the basic SenseBERT V1 dataset, including ESM embeddings and contextual/3D structural features of the mutated residue. Press Ctrl + C during data collection to move on to embedding generation; during embedding generation, Ctrl + C stops the process. Partial progress is saved in both cases. `--skip-collection` goes straight to embeddings over the existing partitions.

**2. FoldX features** (`scripts/foldx_features.py`)

```bash
python scripts/foldx_features.py --dataset dataset.pkl --output foldx_scan.csv \
    --merged-output dataset_foldx.pkl --foldx-bin <FOLDX_BINARY> \
    [--include-binding] [--protein-workers <N>] [--parallel-workers <N>]
```

This step estimates the stability ddG of each mutation, and the binding ddG with `--include-binding` when a complex structure is available. It uses the PDB complex if one exists and falls back to the AlphaFold DB model otherwise.

These calculations are not included in the training dataset, due to the low thorughput of the tool, but this script has been implemented as a reliable signal of protein stability upon mutation.

**3. Feature graph construction** (`scripts/compute_feature_graph.py`)

```bash
python scripts/compute_feature_graph.py --dataset dataset.pkl \
    --output feature_graph.csv --merged-output dataset_final.pkl [--radius 5]
```

For every mutated position, this step computes the hop distance to the nearest functional feature, the number of features within `--radius` hops, and a feature density score over the residue contact graph.

**4. Protein graph store** (`scripts/compute_protein_graph.py`, V2 only)

```bash
python scripts/compute_protein_graph.py --dataset dataset_final.pkl --output graph_store/
```

This step builds the residue graph of each protein (one `<Protein_ID>.pkl` per protein) on the same structure used for the 3D, FoldX and graph features. Proteins whose sequence cannot be fetched get no graph, and the model then sees only the mutated residue for them.

## Training

```bash
python scripts/train.py --input dataset_final.pkl --output results/ [--graphs graph_store/] \
    [--num-epochs 100] [--learning-rate 1e-6] [--device cuda] \
    [--test-size 0.2] [--valid-size 0.1] [--min-seq-id 0.3] \
    [--proteins-of-interest <IDs>] [--drop-tokens <groups>]
```

- `--input`: dataset from step 3
- `--output`: output folder; weights, metrics and figures are saved here
- `--graphs`: graph store from step 4. If omitted, the model is trained without the residue graph (V1).
- `--min-seq-id`: homologous proteins (MMseqs2 clusters at this identity) are kept on the same side of the split
- `--proteins-of-interest`: proteins whose homology clusters always go to the test set (default: `constants.PROTEINS_OF_INTEREST`)
- `--drop-tokens`: ablation, which trains without the given input token groups

**Cross-validation:**

```bash
python scripts/cross_validate.py --input dataset_final.pkl --output results_cv/ --num-folds 5 \
    --cv-epochs 60 [--final-epochs 50] --learning-rate 1e-6 --device cuda [--graphs graph_store/]
```

The folds group homologous proteins (MMseqs2 clusters), and the proteins of interest (FSHR, TSHR, ADRB2) with their homologs are held out together in one fold, the GPCR fold. Each fold's weights are saved in `results_cv/cross_validation/weights/fold_<k>_best_model.pth`; the GPCR fold's file ends in `_GPCR_heldout`, and `cross_validation/folds.json` lists the test proteins of every fold. After the folds, the final model is trained on 100% of the data for `--final-epochs` epochs (default: the median checkpoint epoch of the folds) and saved in `results_cv/final/weights/final_model.pth`. No data is left to evaluate it, so report the cross-validation metrics (`cross_validation/metrics/cv_summary.csv`) and use the final model for inference. `--skip-final` runs only the cross-validation.

If a cross-validation run stops halfway (crash, Ctrl+C, a closed session), finish it in place with `scripts/cross_validate_resume.py`. It reuses the run's split from `folds.json`, trains only the folds that did not finish, re-evaluates the finished ones from their weights, rewrites the summary and trains the final model:

```bash
python scripts/cross_validate_resume.py --run-dir results_cv/ --input dataset_final.pkl --device cuda [--dry-run]
```

Runs made before `args.json` existed need the same training arguments as the original command (`--cv-epochs`, `--learning-rate`, `--graphs`, ...).

**SenseBERT V1** (no residue graph, no 3D features; `SenseBERT_v1` in `sensebert/model.py`) uses the same splits:

```bash
python scripts/train_v1.py --input dataset.pkl --output results_v1/ --device cuda
python scripts/train_v1.py --input dataset.pkl --output results_v1_cv/ --device cuda --cv 5 --cv-epochs 100 [--final-epochs 40]
```

Without `--cv` it trains one train/validation/test split. With `--cv K` it saves the fold weights and the final model as `cross_validate.py` does.

## Validation

**Binary classification:**

```bash
python validation/valid_binary.py --input dataset_final.pkl --output results/ \
    [--weights results/weights/best_model.pth] [--graphs graph_store/] [--device cuda]
```

The split parameters (`--test-size`, `--valid-size`, `--min-seq-id`, `--proteins-of-interest`) are read from the checkpoint when they are omitted. Only set them if you need to override those values. `--graphs` is required if the checkpoint was trained with a graph store.

**Multi-class classification (clustering):**

```bash
python validation/valid_cluster.py --input test_df_clusters.csv --output results_validation/ \
    [--neighbors 15] [--threshold 0.65] [--max-articles 15] [--eco-obo eco.obo] [--device cuda]
```

This compares the concept clusters against mutations with strong experimental evidence in UniProt (manually curated ECO codes).

Contingency tables and ARI/NMI metrics over its `validation_results.csv`:

```bash
python validation/contingence_tables.py --input results_validation/validation_results.csv [--output <OUTPUT_DIR>]
```

## Inference

**Single mutation:**

```bash
python scripts/predict.py -p <UNIPROT_ACCESSION or ENTRY_NAME> -m <MUTATION, e.g. D567N> \
    --esm_model <ESM_MODEL> --weights <best_model.pth> \
    --scores_db <TRAINING_SCORES_CSV/PKL> --reference_pickle <dataset.pkl> \
    [--eve_db <EVE_DIR>] [--device cuda]
```

**Whole protein:**

```bash
python scripts/predict_full_protein.py -p <UNIPROT_ACCESSION or ENTRY_NAME> \
    --esm_model <ESM_MODEL> --weights <best_model.pth> --reference_pickle <dataset.pkl> \
    [--output_csv pathogenic_landscape.csv] [--threshold 0.5] [--batch_size 64] [--device cuda]
```

`--reference_pickle` is the full corpus from `scripts/create_dataset.py`. It is used to reproduce the scaling applied to the ESM score at training time.

**Multi-class classification (clustering):** see `notebooks/clustering_concepts.ipynb`.

## Notebooks

The notebooks read their data paths from environment variables. Set them before starting Jupyter, or inside the notebook with `%env NAME=value`:

| Variable | Notebook | Content |
|---|---|---|
| `SENSEBERT_TEST_DF` | `benchmarking.ipynb` | Test set pickle (`test_df.pkl`) |
| `ALPHAMISSENSE_TSV` | `benchmarking.ipynb` | AlphaMissense scores (`AlphaMissense_hg38_modified.tsv`) |
| `EVE_DIR` | `benchmarking.ipynb`, `clustering_concepts.ipynb` | EVE variant files, one `<GENE>_HUMAN.csv` per gene |
| `SENSEBERT_MULTICLASS_DIR` | `clustering_concepts.ipynb` | Multi-class results (`cluster_files/`, `figures/`) |
| `SENSEBERT_DATASET_DIR` | `visualize_protein_graph.ipynb` | Dataset folder with `dataset_final_test.pkl` and `graph_store/` |

## Authors

Juan Díaz Lara, Alejandro Rodríguez González, Ernestina Menasalvas Ruiz, Paloma Tejera Nevado. Medical Data Analytics Laboratory (MEDAL), Universidad Politécnica de Madrid (UPM). Contact: juan.diaz.lara@alumnos.upm.es

## License

MIT License
