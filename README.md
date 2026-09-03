# Giving Sense to Missense: An Explainable AI Pipeline for Predicting Functional Mutations in 7TMD Receptors

This repository contains code and pre-trained weights for the SenseBERT model, a supervised model that integrates functional and physicochemical context for missense variant effect prediction.
SenseBERT outperforms most state-of-the-art models on the task of binary classification between benign and pathogenic missense mutations in 7TMD receptors.
Also, the presence of a concept layer allows for a non-supervised classification of mutations by their functional effect.

## Citation

When published:

- Giving Sense to Missense: An Explainable AI Pipeline for Predicting Functional Mutations in 7TMD Receptors (2026, ACS-MS).

- Análisis estructural y funcional del receptor de la hormona foliculoestimulante (FSHR): impacto de variantes genéticas y modificaciones postraduccionales en la interacción con FSH y en la señalización celular (2026, Archivo Digital UPM).

## Getting started

To make it easy for you to get started with GitLab, here's a list of recommended next steps.

Already a pro? Just edit this README.md and make it your own. Want to make it easy? [Use the template at the bottom](#editing-this-readme)!

## File tree

``` bash
.
├── clustering_concepts.ipynb # Notebook for multi-class non-supervised classification
├── create_dataset.py # Script for data collection and preprocessing
├── data/
|   ├── input_dataset.pkl
|   ├── results.csv
├── predict.py
├── train.py
├── valid_binary.py
├── valid_cluster.py
├── model.py
├── utils.py
└── environment.yml
```

## Usage

1. Dataset creation

- Data Collection:

```bash
python create_dataset.py --initial-protein <UNIPROT_ID> --model-location <ESM_MODEL_PATH> --dms-input <DMS_INPUT_FILE> --dms-output <OUTPUT_DIR> [--offset-idx <OFFSET>] [--mutation-col <MUTATION_COLUMN>]
```

Ctrl + C to advance to the next step (Embedding Generation). The script will save partial progress to avoid data loss.

- Embedding Generation:
Ctrl + C to interrupt the process at any time. The script will save partial progress to avoid data loss.

2. Training

```bash
python train.py --input <PKL_FILE> --output <OUTPUT_DIR> [--num-epochs <NUM_EPOCHS> --learning-rate <LEARNING_RATE> --device <cuda/cpu> --test-size <TEST_SIZE>]
```

3. Validation

- Binary classification

```bash
python valid_binary.py --input <PKL_FILE> --output <OUTPUT_DIR> [--device <cuda/cpu> --test-size <TEST_SIZE> --weights <WEIGHTS_PATH>]
```

- Multi-class classification (clustering)

```bash
    python valid_cluster.py --input <input_file> \
                            --keywords <keywords_file> \
                            --gene <gene_symbol> \
                            --gene-synonyms <synonym1> <synonym2> ... \
                            --output-dir <output_directory> \
                            [--ncbi-api-key <API_KEY>] \
                            [--device <cuda|cpu>] \
                            [--max-workers <num_threads>]
```

4. Inference

- Binary classification

```bash
python predict.py -p <UniProt Accession or Entry Name> --esm_model <path to local ESM model .pt file> --weights <path to SenseBERT weights> --output_csv <output CSV path> --threshold <pathogenicity threshold> --batch_size <batch size for inference> --device <cuda or cpu>
```

- Multi-class classification (clustering)

Implementation in Jupyter Notebook (clustering_concepts.ipynb)


## Integrate with your tools

- [ ] [Set up project integrations](https://medal.ctb.upm.es/internal/gitlab/jdiaz/2026_diaz_lara_ms_acs/-/settings/integrations)

## Collaborate with your team

- [ ] [Invite team members and collaborators](https://docs.gitlab.com/ee/user/project/members/)
- [ ] [Create a new merge request](https://docs.gitlab.com/ee/user/project/merge_requests/creating_merge_requests.html)
- [ ] [Automatically close issues from merge requests](https://docs.gitlab.com/ee/user/project/issues/managing_issues.html#closing-issues-automatically)
- [ ] [Enable merge request approvals](https://docs.gitlab.com/ee/user/project/merge_requests/approvals/)
- [ ] [Set auto-merge](https://docs.gitlab.com/user/project/merge_requests/auto_merge/)

## Test and Deploy

Use the built-in continuous integration in GitLab.

- [ ] [Get started with GitLab CI/CD](https://docs.gitlab.com/ee/ci/quick_start/)
- [ ] [Analyze your code for known vulnerabilities with Static Application Security Testing (SAST)](https://docs.gitlab.com/ee/user/application_security/sast/)
- [ ] [Deploy to Kubernetes, Amazon EC2, or Amazon ECS using Auto Deploy](https://docs.gitlab.com/ee/topics/autodevops/requirements.html)
- [ ] [Use pull-based deployments for improved Kubernetes management](https://docs.gitlab.com/ee/user/clusters/agent/)
- [ ] [Set up protected environments](https://docs.gitlab.com/ee/ci/environments/protected_environments.html)

***
