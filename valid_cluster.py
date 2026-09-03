#!/usr/bin/env python3
"""
valid_cluster.py
===========================================================================
Pipeline for the validation of clustering predictions using bibliographical data.
This script performs rsID resolution, PubMed/PMC querying, full-text validation,
three-model zero-shot soft voting, and proximity-based score interpolation.

Usage:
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

Example:
```bash
    python valid_cluster.py --input cluster_scores_FSHR_HUMAN.xlsx \
                            --keywords keywords.xlsx \
                            --gene FSHR \
                            --gene-synonyms "FSHR" "follicle-stimulating hormone receptor" "FSH receptor" \
                            --output-dir ./results \
                            --ncbi-api-key <YOUR_KEY>
```

Author: Juan Díaz Lara, Alejandro Rodríguez González, Ernestina Menasalvas Ruiz, Paloma Tejera Nevado
Contact: juan.diaz.lara@alumnos.upm.es
Groups: Medical Data Analytics Laboratory (MEDAL), Universidad Politécnica de Madrid (UPM)
License: MIT License
Version: 1.0
Maintainer: Juan Díaz Lara
"""

import argparse
import ast
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import requests
from transformers import pipeline

# ============================================================
# CONSTANTS & MAPPINGS
# ============================================================
AA_3_LETTERS = {
    'A': 'Ala', 'R': 'Arg', 'N': 'Asn', 'D': 'Asp', 'C': 'Cys',
    'Q': 'Gln', 'E': 'Glu', 'G': 'Gly', 'H': 'His', 'I': 'Ile',
    'L': 'Leu', 'K': 'Lys', 'M': 'Met', 'F': 'Phe', 'P': 'Pro',
    'S': 'Ser', 'T': 'Thr', 'W': 'Trp', 'Y': 'Tyr', 'V': 'Val',
}


# ============================================================
# UTILITIES & RATE LIMITING
# ============================================================
class RateLimiter:
    """Thread-safe token-bucket rate limiter."""
    def __init__(self, max_calls_per_second):
        self.interval = 1.0 / max(float(max_calls_per_second), 0.1)
        self.lock = threading.Lock()
        self.last_call = 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            elapsed = now - self.last_call
            sleep_time = self.interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            self.last_call = time.time()


def unique_list(seq):
    """Preserves order while eliminating duplicates."""
    return list(dict.fromkeys(seq))


def parse_mutation(mutation_str):
    """Parses single-letter mutation like 'R573C' into ('R', 573, 'C')."""
    m = re.match(r'^([A-Za-z])\s*(\d+)\s*([A-Za-z])$', str(mutation_str).strip())
    if not m:
        return None, None, None
    return m.group(1).upper(), int(m.group(2)), m.group(3).upper()


def generate_nomenclature_variants(aa_orig, pos, aa_new):
    """Generates standard biochemical naming variants for literature queries."""
    variants = [f"{aa_orig}{pos}{aa_new}"]
    three_orig = AA_3_LETTERS.get(aa_orig)
    three_new = AA_3_LETTERS.get(aa_new)
    if three_orig and three_new:
        variants.extend([
            f"{three_orig}{pos}{three_new}",
            f"p.{three_orig}{pos}{three_new}",
            f"{three_orig.lower()}{pos}-to-{three_new.lower()}",
            f"{three_orig}{pos}->{three_new}"
        ])
    return unique_list(variants)


def load_input_table(file_path):
    """Loads CSV, XLSX, or XLS files."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(file_path)
    return pd.read_csv(file_path)


# ============================================================
# STAGE 1: ENSEMBL VEP BATCH rsID SEARCH
# ============================================================
def get_ensembl_canonical_protein(gene_name):
    """Retrieves ENSP canonical translation ID from Ensembl REST API."""
    url = f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{gene_name}?expand=1"
    headers = {"Content-Type": "application/json"}
    try:
        res = requests.get(url, headers=headers, timeout=15)
        if not res.ok:
            return None
        data = res.json()
        transcripts = data.get('Transcript', [])
        for tx in transcripts:
            if tx.get('is_canonical') == 1 and tx.get('Translation'):
                return tx['Translation']['id']
        for tx in transcripts:
            if tx.get('Translation'):
                return tx['Translation']['id']
    except requests.exceptions.RequestException as e:
        print(f"  [Ensembl] Connection error resolving protein for '{gene_name}': {e}")
    return None


def fetch_rsids_ensembl_batch(protein_id, mutation_tuples, rate_limiter, batch_size=200):
    """Queries Ensembl VEP via batched POST requests to map mutations to rsIDs."""
    results = {}
    if not protein_id:
        return results

    hgvs_to_mut = {}
    for aa_orig, pos, aa_new in mutation_tuples:
        if not aa_orig or aa_orig not in AA_3_LETTERS or aa_new not in AA_3_LETTERS:
            continue
        hgvsp = f"{protein_id}:p.{AA_3_LETTERS[aa_orig]}{pos}{AA_3_LETTERS[aa_new]}"
        hgvs_to_mut[hgvsp] = (aa_orig, pos, aa_new)

    hgvs_keys = list(hgvs_to_mut.keys())
    if not hgvs_keys:
        return results

    url = "https://rest.ensembl.org/vep/human/hgvs"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}

    for i in range(0, len(hgvs_keys), batch_size):
        batch = hgvs_keys[i:i + batch_size]
        for attempt in range(3):
            rate_limiter.wait()
            try:
                res = requests.post(url, headers=headers, json={"hgvs_notations": batch}, timeout=30)
                if res.ok:
                    data = res.json()
                    for entry in data:
                        input_key = entry.get("input")
                        if input_key not in hgvs_to_mut:
                            continue
                        found_rsid = None
                        for var in entry.get("colocated_variants", []):
                            var_id = var.get("id", "")
                            if var_id.startswith("rs"):
                                found_rsid = var_id
                                break
                        results[hgvs_to_mut[input_key]] = found_rsid
                    break
                elif res.status_code == 429:
                    time.sleep(2 * (attempt + 1))
            except requests.exceptions.RequestException:
                break
    return results


# ============================================================
# STAGE 2: PUBMED RETRIEVAL (ESEARCH & EFETCH)
# ============================================================
def build_esearch_query(mutation_raw, rsid, gene_synonyms):
    gene_terms = " OR ".join([f'"{g}"[tiab]' for g in gene_synonyms])
    aa_orig, pos, aa_new = parse_mutation(mutation_raw)
    variants = generate_nomenclature_variants(aa_orig, pos, aa_new) if aa_orig else [str(mutation_raw).strip()]

    terms = [f'"{v}"[tiab]' for v in variants]
    if rsid:
        terms.append(f'"{rsid}"[tiab]')
    return f"({gene_terms}) AND ({' OR '.join(terms)})"


def query_pubmed_esearch(query, rate_limiter, api_key=None, retmax=200):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {'db': 'pubmed', 'term': query, 'retmode': 'xml', 'retmax': retmax}
    if api_key:
        params['api_key'] = api_key

    for attempt in range(5):
        rate_limiter.wait()
        try:
            res = requests.get(url, params=params, timeout=30)
            if res.status_code == 200:
                return re.findall(r'<Id>(\d+)</Id>', res.text)
            elif res.status_code == 429:
                time.sleep(2 ** attempt)
        except requests.exceptions.RequestException:
            pass
    return []


def efetch_abstracts_batch(pmids, rate_limiter, api_key=None):
    if not pmids:
        return {}
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {'db': 'pubmed', 'id': ",".join(pmids), 'retmode': 'xml'}
    if api_key:
        params['api_key'] = api_key

    for attempt in range(5):
        rate_limiter.wait()
        try:
            res = requests.post(url, data=params, timeout=40)
            if res.status_code == 200:
                try:
                    root = ET.fromstring(res.content)
                except ET.ParseError:
                    return {pmid: "" for pmid in pmids}

                results = {}
                for article in root.findall(".//PubmedArticle"):
                    pmid_el = article.find(".//PMID")
                    if pmid_el is None or not pmid_el.text:
                        continue
                    pmid = pmid_el.text.strip()
                    parts = ["".join(ab.itertext()).strip() for ab in article.findall(".//Abstract/AbstractText")]
                    parts = [p for p in parts if p]
                    if parts:
                        results[pmid] = " ".join(parts)
                    else:
                        title = article.findtext(".//ArticleTitle") or ""
                        results[pmid] = f"[Title only] {title}".strip()

                for pmid in pmids:
                    results.setdefault(pmid, "")
                return results
            elif res.status_code == 429:
                time.sleep(2 ** attempt)
        except requests.exceptions.RequestException:
            pass
    return {pmid: "" for pmid in pmids}


# ============================================================
# STAGE 3: FULL PAPER EXTRACTION & FILTERING (PMC)
# ============================================================
def map_pmids_to_pmcids(pmids, rate_limiter, api_key=None):
    """Resolves PMIDs to PMCIDs via NCBI ID Converter API."""
    if not pmids:
        return {}
    mapping = {}
    url = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
    params = {"ids": ",".join(pmids), "format": "json"}
    if api_key:
        params["api_key"] = api_key

    rate_limiter.wait()
    try:
        res = requests.get(url, params=params, timeout=20)
        if res.ok:
            for record in res.json().get("records", []):
                if "pmcid" in record and "pmid" in record:
                    mapping[str(record["pmid"])] = str(record["pmcid"])
    except requests.exceptions.RequestException:
        pass
    return mapping


def fetch_pmc_full_text(pmcid, rate_limiter):
    """Fetches full-text passages from PMC BioC JSON API."""
    url = f"https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmcid}/unicode"
    rate_limiter.wait()
    try:
        res = requests.get(url, timeout=30)
        if res.ok:
            data = res.json()
            passages = []
            for doc in data.get("documents", []):
                for passage in doc.get("passages", []):
                    text = passage.get("text", "")
                    if text:
                        passages.append(text)
            return " ".join(passages)
    except requests.exceptions.RequestException:
        pass
    return ""


def verify_functional_relevance(mutation_str, text, gene_synonyms):
    """
    Validates whether the specific substitution pattern and the target protein
    co-occur within the paper context.
    """
    if not text:
        return False

    aa_orig, pos, aa_new = parse_mutation(mutation_str)
    patterns = [re.escape(str(mutation_str))]
    if aa_orig:
        long_name = f"{AA_3_LETTERS[aa_orig]}{pos}{AA_3_LETTERS[aa_new]}"
        patterns.extend([
            re.escape(long_name),
            re.escape(f"p.{long_name}"),
            re.escape(f"p.{mutation_str}"),
            re.escape(f"{AA_3_LETTERS[aa_orig].lower()}{pos}-to-{AA_3_LETTERS[aa_new].lower()}")
        ])

    mut_pattern = re.compile(r'\b(' + '|'.join(patterns) + r')\b', re.IGNORECASE)
    gene_pattern = re.compile(r'\b(' + '|'.join([re.escape(g) for g in gene_synonyms]) + r')\b', re.IGNORECASE)

    has_mutation = bool(mut_pattern.search(text))
    has_gene = bool(gene_pattern.search(text))
    return has_mutation and has_gene


# ============================================================
# STAGE 4: THREE-LLM SOFT VOTING ENSEMBLE
# ============================================================
def ensemble_soft_voting(models, text, candidate_labels):
    """
    Applies soft voting over model predictions weighted dynamically by their top confidence.
    """
    predictions = [model(text, candidate_labels=candidate_labels) for model in models]
    top_confs = [pred["scores"][0] for pred in predictions]
    total_conf = sum(top_confs) if sum(top_confs) > 0 else 1.0
    weights = [c / total_conf for c in top_confs]

    combined_scores = {label: 0.0 for label in candidate_labels}
    for pred, weight in zip(predictions, weights):
        for label, score in zip(pred["labels"], pred["scores"]):
            combined_scores[label] += score * weight

    best_label = max(combined_scores, key=combined_scores.get)
    return best_label, combined_scores[best_label]


# ============================================================
# STAGE 5: EVALUATION & PROXIMITY SCORING (KNN KERNEL)
# ============================================================
def safe_parse_vector(v):
    if isinstance(v, (list, np.ndarray)):
        return np.array(v, dtype=float)
    if isinstance(v, str):
        v = v.strip()
        if v.startswith("[") and v.endswith("]"):
            return np.array(ast.literal_eval(v), dtype=float)
        return np.array([float(x) for x in re.split(r'[,;\s]+', v) if x], dtype=float)
    return np.zeros(1, dtype=float)


def compute_proximity_score(target_vec, ref_vectors, ref_scores, bandwidth=10.0, distance_threshold=5.0):
    if len(ref_vectors) == 0:
        return 0.0
    diff = ref_vectors - target_vec
    sq_dist = np.sum(diff ** 2, axis=-1)
    weights = np.exp(-sq_dist / (2.0 * (bandwidth ** 2))) * ref_scores

    mask = sq_dist < distance_threshold
    num = np.sum(weights[mask])
    den = np.sum(weights)
    return float(num / den) if den > 0 else 0.0


# ============================================================
# MAIN ORCHESTRATION PIPELINE
# ============================================================
def parse_arguments():
    parser = argparse.ArgumentParser(description="Multi-stage Mutation Functional Validation Pipeline")
    parser.add_argument("--input", required=True, help="Input Excel/CSV file with mutations")
    parser.add_argument("--keywords", required=True, help="Excel file containing functional target labels")
    parser.add_argument("--output-dir", default="./output", help="Directory to save output files")
    parser.add_argument("--gene", default="FSHR", help="HGNC Gene symbol")
    parser.add_argument("--gene-synonyms", nargs="+", default=["FSHR", "follicle-stimulating hormone receptor", "FSH receptor"])
    parser.add_argument("--ncbi-api-key", default=None, help="NCBI Entrez API Key")
    parser.add_argument("--device", type=int, default=-1, help="CUDA device index (-1 for CPU)")
    parser.add_argument("--max-workers", type=int, default=4, help="Parallel threads for network queries")
    return parser.parse_args()


def main():
    args = parse_arguments()
    os.makedirs(args.output_dir, exist_ok=True)

    print(">>> Loading input dataset...")
    df_raw = load_input_table(args.input)
    col_mut = "nomenclatura" if "nomenclatura" in df_raw.columns else df_raw.columns[0]
    mutations = df_raw[col_mut].astype(str).str.strip().tolist()

    concept_col = next((c for c in df_raw.columns if "vector_conceptos" in c.lower()), None)
    cluster_col = next((c for c in df_raw.columns if "cluster" in c.lower()), None)

    # --- Step 1: Ensembl VEP rsID Extraction ---
    print(">>> Querying Ensembl VEP for variant rsIDs...")
    ensembl_limiter = RateLimiter(8)
    protein_id = get_ensembl_canonical_protein(args.gene)
    parsed_mutations = [parse_mutation(m) for m in mutations]
    rsid_map = fetch_rsids_ensembl_batch(protein_id, parsed_mutations, ensembl_limiter)

    # --- Step 2: PubMed Search (Nomenclature OR rsID) ---
    print(">>> Searching PubMed for publications matching nomenclature/rsIDs...")
    ncbi_qps = 8 if args.ncbi_api_key else 2
    ncbi_limiter = RateLimiter(ncbi_qps)

    search_records = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {}
        for idx, mut in enumerate(mutations):
            tup = parse_mutation(mut)
            rsid = rsid_map.get(tup)
            query = build_esearch_query(mut, rsid, args.gene_synonyms)
            futures[executor.submit(query_pubmed_esearch, query, ncbi_limiter, args.ncbi_api_key)] = (idx, mut, rsid)

        for future in as_completed(futures):
            idx, mut, rsid = futures[future]
            pmids = future.result()
            search_records.append({"idx": idx, "mutation": mut, "rsid": rsid or "", "pmids": pmids})

    search_records.sort(key=lambda x: x["idx"])

    # --- Step 3: Paper Retrieval & Validation (Abstract & PMC Full-Text) ---
    print(">>> Retrieving literature and executing strict functional relevance filtering...")
    all_unique_pmids = unique_list([p for r in search_records for p in r["pmids"]])
    abstracts_map = {}
    for i in range(0, len(all_unique_pmids), 200):
        batch = all_unique_pmids[i:i + 200]
        abstracts_map.update(efetch_abstracts_batch(batch, ncbi_limiter, args.ncbi_api_key))

    pmc_id_map = map_pmids_to_pmcids(all_unique_pmids, ncbi_limiter, args.ncbi_api_key)

    described_mutations = []
    non_described_mutations = []

    for item in search_records:
        mut = item["mutation"]
        confirmed_texts = []
        confirmed_pmids = []

        for pmid in item["pmids"]:
            text_context = abstracts_map.get(pmid, "")
            # If PMC full text is accessible, prefer it for exhaustive searching
            if pmid in pmc_id_map:
                full_text = fetch_pmc_full_text(pmc_id_map[pmid], ncbi_limiter)
                if full_text:
                    text_context = full_text

            if verify_functional_relevance(mut, text_context, args.gene_synonyms):
                confirmed_pmids.append(pmid)
                confirmed_texts.append(text_context)

        orig_row = df_raw.iloc[item["idx"]]
        vector_val = orig_row[concept_col] if concept_col else []
        cluster_val = orig_row[cluster_col] if cluster_col else np.nan

        if confirmed_pmids:
            described_mutations.append({
                "mutation": mut,
                "rsid": item["rsid"],
                "pmids": ";".join(confirmed_pmids),
                "combined_text": " ".join(confirmed_texts)[:3500],
                "vector_conceptos": vector_val,
                "cluster": cluster_val
            })
        else:
            non_described_mutations.append({
                "mutation": mut,
                "rsid": item["rsid"],
                "pmids": "",
                "vector_conceptos": vector_val,
                "cluster": cluster_val
            })

    print(f"    - Described mutations (confirmed in literature): {len(described_mutations)}")
    print(f"    - Non-described mutations: {len(non_described_mutations)}")

    # --- Step 4: Three-LLM Soft Voting Classification ---
    df_desc = pd.DataFrame(described_mutations)
    df_non_desc = pd.DataFrame(non_described_mutations)

    df_keywords = pd.read_excel(args.keywords)
    candidate_labels = [str(k).strip() for k in df_keywords["Tipo Efecto"].dropna().unique()]
    label_to_cluster_idx = {lbl: idx for idx, lbl in enumerate(candidate_labels)}

    if not df_desc.empty:
        print(">>> Initializing transformer zero-shot classification ensemble...")
        cls_deberta = pipeline("zero-shot-classification", model="MoritzLaurer/DeBERTa-v3-large-mnli", device=args.device)
        cls_bart = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=args.device)
        cls_biobert = pipeline("zero-shot-classification", model="pritamdeka/BioBERT-mnli-snli-scinli", device=args.device)
        models = [cls_deberta, cls_bart, cls_biobert]

        print(">>> Processing literature with LLM ensemble...")
        predicted_effects = []
        confidences = []

        for text in df_desc["combined_text"]:
            pred_label, conf = ensemble_soft_voting(models, text, candidate_labels)
            predicted_effects.append(pred_label)
            confidences.append(conf)

        df_desc["described_effect"] = predicted_effects
        df_desc["confidence"] = confidences

        # Clustering accuracy: compare predicted label index with cluster ID
        mapped_pred_idx = df_desc["described_effect"].map(label_to_cluster_idx)
        df_desc["accuracy_score"] = (mapped_pred_idx == df_desc["cluster"]).astype(int)
    else:
        df_desc["described_effect"] = []
        df_desc["confidence"] = []
        df_desc["accuracy_score"] = []

    # --- Step 5: Proximity-Based Scoring for Non-Described Mutations ---
    print(">>> Computing proximity-based scores for non-described variants...")
    if not df_non_desc.empty:
        if not df_desc.empty and df_desc["accuracy_score"].notna().any():
            ref_vectors = np.array([safe_parse_vector(v) for v in df_desc["vector_conceptos"]])
            ref_scores = df_desc["accuracy_score"].to_numpy(dtype=float)

            prox_scores = []
            for v in df_non_desc["vector_conceptos"]:
                target_vec = safe_parse_vector(v)
                score = compute_proximity_score(target_vec, ref_vectors, ref_scores)
                prox_scores.append(score)
            df_non_desc["proximity_score"] = prox_scores
        else:
            df_non_desc["proximity_score"] = 0.0

    # Clean intermediate full texts before serialization
    if "combined_text" in df_desc.columns:
        df_desc.drop(columns=["combined_text"], inplace=True)

    out_file = os.path.join(args.output_dir, "validation_results.xlsx")
    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        df_desc.to_excel(writer, sheet_name="described_mutations", index=False)
        df_non_desc.to_excel(writer, sheet_name="non_described_mutations", index=False)

    print(f">>> Complete. Output saved successfully to: {out_file}")


if __name__ == "__main__":
    main()