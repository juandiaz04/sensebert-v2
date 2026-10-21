# SenseBERT

**Giving Sense to Missense: An Explainable AI Pipeline for Predicting Functional Mutations in 7TMD Receptors**

SenseBERT is a supervised classification model for _missense_ mutations. It uses ESM as a structural base for transfer learning, and enriches its representations with features that describe the cellular, functional and physicochemical context of each mutation.

SenseBERT outperforms most state-of-the-art models at binary classification of benign vs. pathogenic missense mutations in 7TMD receptors. Its concept layer also supports unsupervised classification of mutations by their functional effect.

## Model versions

**V1:** Trains on information about the mutated amino acid, such as the domain and secondary structure around the mutation site and its post-translational modifications. It goes further than purely sequence-based models, but it is only fine-tuned on binary classification. If multi-class classification is run with V1 weights, the results will mostly reflect the pathogenicity of the mutation.

**V2 (beta):** Adds a GNN layer (`ResidueGraphEncoder` in `model.py`) that processes a graph of the protein's most stable complex. Each amino acid is a node carrying UniProt annotations (sites, PTM chemical type, topology) and 3D structural features (closeness, betweenness, salt bridges, interfaces with other residues or ligands, and AlphaFold pLDDT), along with its distance to the mutated residue in contact hops.

An edge connects every pair of residues whose side-chain centers of mass are ≤ 5 Å apart (CA for glycine), plus every pair of sequence neighbours (i, i+1). For each mutation, the model looks at the residues within 2 contact hops of the mutated one, closest first, up to 48 nodes. These values are set in `constants.json`.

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

| Package | Purpose |
|---|---|
| numpy, pandas, scipy | Data handling, statistics (Spearman, Mahalanobis) |
| scikit-learn | Scaling, metrics, splits, decision-tree explainability |
| networkx | Residue contact graphs (3D centralities, PTM graph features) |
| matplotlib, seaborn | Training/validation plots |
| tqdm, requests | Progress bars; UniProt / RCSB / AlphaFold DB / EBI APIs |
| biopython | PDB parsing |
| mmseqs2 (bioconda) | Homology clustering for the train/valid/test split |
| torch 2.5.1 (CUDA 12.1, pip) | Model training and inference |
| transformers (<4.50), huggingface_hub (<1.0) | SapBERT vocabulary mapping, zero-shot classification |
| fair-esm | ESM-1v embeddings and scores |

PyTorch is installed from the official pip wheels, not the conda `pytorch` channel.

**External (not in the environment):**

- FoldX 5 binary (academic license, https://foldxsuite.crg.eu/), passed with `--foldx-bin` to `foldx_features.py`.
- ESM-1v weights (`esm1v_t33_650M_UR90S_1`), passed with `--model-location` to `create_dataset.py` (and `--esm_model` to the inference scripts). You can pass either a local `.pt` file or the model name; with the name, fair-esm downloads the weights and caches them on first use.

## File tree

```bash
.
├── create_dataset.py          # Step 1: UniProt data collection, 3D features, ESM embeddings
├── foldx_features.py          # Step 2: FoldX stability/binding ddG features
├── compute_feature_graph.py   # Step 3: graph-based PTM proximity features (uses ptm_graph_features.py)
├── compute_protein_graph.py   # Step 4: residue graph store for V2 (uses protein_graph.py)
├── split.py                   # Optional: builds and inspects the train/valid/test split without training
├── train.py                   # Training
├── cross_validate.py          # K-fold cross-validation
├── valid_binary.py            # Binary classification validation
├── valid_cluster.py           # Functional validation of concept clusters
├── predict.py                 # Inference for a single mutation
├── predict_full_protein.py    # Inference for every possible missense mutation in a protein
├── clustering_concepts.ipynb  # Multi-class unsupervised classification (clustering)
├── model.py                   # SenseBERT architecture
├── utils.py
├── constants.py / constants.json
└── environment.yml
```

## Dataset generation

The dataset is built in four steps. Every step resumes where it left off: progress is saved as it goes, and proteins that are already processed are skipped on a re-run.

**1. Base dataset** (`create_dataset.py`)

```bash
python create_dataset.py --initial-protein <UNIPROT_ID> --model-location <ESM_MODEL> \
    --dms-input partitions/ --dms-output dataset.pkl \
    [--offset-idx <OFFSET>] [--mutation-col <MUTATION_COLUMN>] [--skip-collection]
```

This step builds the basic SenseBERT V1 dataset, including ESM embeddings and contextual/3D structural features of the mutated residue. Press Ctrl + C during data collection to move on to embedding generation; during embedding generation, Ctrl + C stops the process. Partial progress is saved in both cases. `--skip-collection` goes straight to embeddings over the existing partitions.

**2. FoldX features** (`foldx_features.py`)

```bash
python foldx_features.py --dataset dataset.pkl --output foldx_scan.csv \
    --merged-output dataset_foldx.pkl --foldx-bin <FOLDX_BINARY> \
    [--include-binding] [--protein-workers <N>] [--parallel-workers <N>]
```

This step estimates the stability ddG of each mutation, and the binding ddG with `--include-binding` when a complex structure is available. It uses the PDB complex if one exists and falls back to the AlphaFold DB model otherwise.

**3. PTM graph features** (`compute_feature_graph.py`)

```bash
python compute_feature_graph.py --dataset dataset_foldx.pkl \
    --output ptm_graph.csv --merged-output dataset_final.pkl [--radius 5]
```

For every mutated position, this step computes the hop distance to the nearest PTM, the number of PTMs within `--radius` hops, and a PTM density score over the residue contact graph.

**4. Protein graph store** (`compute_protein_graph.py`, V2 only)

```bash
python compute_protein_graph.py --dataset dataset_final.pkl --output graph_store/
```

This step builds the residue graph of each protein (one `<Protein_ID>.pkl` per protein) on the same structure used for the 3D, FoldX and PTM-graph features. Proteins whose sequence cannot be fetched get no graph, and the model then sees only the mutated residue for them.

## Training

```bash
python train.py --input dataset_final.pkl --output results/ [--graphs graph_store/] \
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
python cross_validate.py --input dataset_final.pkl --output results_cv/ --num-folds 5 \
    --num-epochs 60 --learning-rate 1e-6 --device cuda [--graphs graph_store/]
```

## Validation

**Binary classification:**

```bash
python valid_binary.py --input dataset_final.pkl --output results/ \
    [--weights results/weights/best_model.pth] [--graphs graph_store/] [--device cuda]
```

The split parameters (`--test-size`, `--valid-size`, `--min-seq-id`, `--proteins-of-interest`) are read from the checkpoint when they are omitted. Only set them if you need to override those values. `--graphs` is required if the checkpoint was trained with a graph store.

**Multi-class classification (clustering):**

```bash
python valid_cluster.py --input test_df_clusters.csv --output results_validation/ \
    [--neighbors 15] [--threshold 0.65] [--max-articles 15] [--eco-obo eco.obo] [--device cuda]
```

This compares the concept clusters against mutations with strong experimental evidence in UniProt (manually curated ECO codes).

## Inference

**Single mutation:**

```bash
python predict.py -p <UNIPROT_ACCESSION or ENTRY_NAME> -m <MUTATION, e.g. D567N> \
    --esm_model <ESM_MODEL> --weights <best_model.pth> \
    --scores_db <TRAINING_SCORES_CSV/PKL> --reference_pickle <dataset.pkl> \
    [--eve_db <EVE_DIR>] [--device cuda]
```

**Whole protein:**

```bash
python predict_full_protein.py -p <UNIPROT_ACCESSION or ENTRY_NAME> \
    --esm_model <ESM_MODEL> --weights <best_model.pth> --reference_pickle <dataset.pkl> \
    [--output_csv pathogenic_landscape.csv] [--threshold 0.5] [--batch_size 64] [--device cuda]
```

`--reference_pickle` is the full corpus from `create_dataset.py`. It is used to reproduce the scaling applied to the ESM score at training time.

**Multi-class classification (clustering):** see `clustering_concepts.ipynb`.

## Authors

Juan Díaz Lara, Alejandro Rodríguez González, Ernestina Menasalvas Ruiz, Paloma Tejera Nevado. Medical Data Analytics Laboratory (MEDAL), Universidad Politécnica de Madrid (UPM). Contact: juan.diaz.lara@alumnos.upm.es

## License

MIT License
