#!/usr/bin/env python3
"""
valid_cluster.py
===========================================================================
Pipeline para la validación funcional de clusters de SenseBERT:
1. Búsqueda en PubMed/PMC para separar mutaciones descritas vs. no descritas.
   Solo se consideran ground truth las mutaciones con evidencia ROBUSTA en
   UniProt (códigos ECO experimentales con curación manual, ver ROBUST_ECO_CODES),
   tanto variantes naturales como mutagénesis dirigida.
2. Soft voting con ensamble de 3 LLMs para determinar el fenotipo experimental
   (solo sobre mutaciones con evidencia robusta).
   Si no hay suficiente certeza o la evidencia es ambigua, se marca como NO descrita.
3. Imputación de fenotipo en mutaciones no descritas mediante k-NN en el espacio
   de conceptos normalizado (L2), usando exclusivamente semillas biológicamente funcionales.
4. Exportación de tablas de contingencia consolidadas y métricas ARI/NMI.
"""

import os
import re
import sys
import ast
import time
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
import numpy as np
import requests
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
from sensebert.constants import aa1_to_3, aa3_to_1

# Desactivar restricciones de serialización de torch.load
import transformers.modeling_utils as hf_mu
hf_mu.check_torch_load_is_safe = lambda: None

from transformers import pipeline


# =============================================================================
# TAXONOMÍA FUNCIONAL Y DICCIONARIO DE KEYWORDS
# =============================================================================
TAXONOMY_KEYWORDS = {
    "promiscous_activation": [
        "activating mutation", "constitutively activating mutation", "constitutively active mutant",
        "constitutive activity", "gain-of-function", "autonomous signaling", "fsh-independent",
        "promiscuous activation", "promiscuous glycoprotein hormone receptor activation",
        "cross-reactivity to hcg", "cross-reactivity to tsh", "increased basal camp",
        "enhanced signal transduction", "altered agonist-stimulated desensitization and internalization",
        "gain of function", "gof", "constitutive activation", "constitutively active",
        "hyperactive", "hyperactivation", "overactive", "increased basal activity",
        "ligand-independent activation", "spontaneous activation", "hypersensitive",
        "increased signaling", "enhanced activity"
    ],
    "signaling_failure": [
        "inactivating mutation", "loss-of-function", "signaling failure", "hypoactivation",
        "impaired signal transduction", "attenuated signal transduction", "completely inactive",
        "no response to fsh", "reduced cell surface expression", "intracellular sequestration",
        "impaired targeting to the cell membrane", "does not bind fsh", "abolish camp response",
        "impaired camp/pka signaling", "blockade of follicular maturation", "ovarian failure",
        "primary amenorrhea", "hypergonadotrophic ovarian failure", "infertility",
        "loss of function", "lof", "inactivating", "inactive", "impaired signaling",
        "impaired signalling", "defective signaling", "abolished signaling", "abolished signalling",
        "abolished response", "no response", "lack of response", "failure to signal",
        "reduced activity", "decreased activity", "non-functional", "nonfunctional",
        "null mutation", "dominant negative", "unresponsiveness", "receptor dead"
    ],
    "structural_pathogenic": [
        "mutant receptor", "structural change", "conformational change", "altered intracellular folding",
        "loss of interhelical connectivity", "weakened interhelical locks", "trafficking-defective",
        "defective membrane expression", "intracellularly sequestered", "plasma membrane expression reduced",
        "receptor in the inactive state", "structural disruptions", "pathogenic variant",
        "disease-causing variant", "pathogenic", "deleterious", "disease-causing", "misfolding",
        "misfolded", "destabilizing", "destabilising", "protein destabilization",
        "structurally unstable", "trafficking defective", "defective trafficking",
        "retained in er", "intracellular retention", "abnormal folding", "impaired expression"
    ],
    "structural_benign": [
        "wild-type", "no detectable effect", "similar to wild-type", "comparable to wild-type",
        "normal signaling", "preserved receptor expression", "retains response to fsh",
        "no effect on basal camp response", "no effect on cell surface expression",
        "allelic variant", "benign variant", "polymorphic variant", "nonpathogenic variant",
        "benign", "tolerated", "neutral variant", "neutral", "polymorphism",
        "naturally occurring polymorphism", "wild-type like", "wild type like", "wt-like",
        "normal activity", "no effect", "harmless", "non-pathogenic"
    ],
    "unknown": [
        "novel mutation", "unidentified mutation", "previously unreported mutation",
        "unknown functional consequences", "no functional studies",
        "functional effect not determined", "effect not established", "role unclear",
        "phenotype not known", "not yet clear", "rare variant", "variant of uncertain significance",
        "vus", "unclear effect", "ambiguous effect", "unclassified variant"
    ]
}

# Clases funcionales contrastadas que actuarán como semillas (seeds) para el k-NN
SEED_CLASSES = [
    "promiscous_activation",
    "signaling_failure",
    "structural_pathogenic",
    "structural_benign"
]

# Descripciones de las clases funcionales para el LLM (zero-shot classification)
CANDIDATE_LABELS = [
    "promiscuous activation or constitutive signaling",
    "signaling failure or loss of functional response",
    "structural pathogenic disruption or destabilizing misfolding",
    "structural benign variant with wild-type behavior"
]

# Diccionario de mapeo entre clases y descripciones
LABEL_TO_CLASS = {
    "promiscuous activation or constitutive signaling": "promiscous_activation",
    "signaling failure or loss of functional response": "signaling_failure",
    "structural pathogenic disruption or destabilizing misfolding": "structural_pathogenic",
    "structural benign variant with wild-type behavior": "structural_benign"
}

# Diccionario bidireccional / mapeos estándar de GPCRs
GENE_TO_UNIPROT = {
    "FSHR": "P23945",
    "ADRB2": "P07550",
    "TSHR": "P16473"
}

UNIPROT_TO_GENE = {v: k for k, v in GENE_TO_UNIPROT.items()}

# Códigos ECO (Evidence & Conclusion Ontology) considerados evidencia robusta:
# evidencia experimental revisada manualmente por curadores. Se calculan en
# main() desde eco.obo como los términos que descienden (is_a) a la vez de
# ECO_EXPERIMENTAL_ROOT y de ECO_MANUAL_ROOT. Quedan fuera, entre otros,
# ECO:0000313 (imported information used in automatic assertion, p.ej.
# importaciones automáticas de ClinVar/estudios a gran escala), ECO:0000250
# (similitud de secuencia), ECO:0000303 (author statement) y ECO:0000305
# (inferencia del curador).
ECO_OBO_URL = "http://purl.obolibrary.org/obo/eco.obo"
ECO_EXPERIMENTAL_ROOT = "ECO:0000006"  # experimental evidence
ECO_MANUAL_ROOT = "ECO:0000352"        # evidence used in manual assertion

# Lista fija de respaldo si no se puede descargar/leer eco.obo.
ROBUST_ECO_CODES_FALLBACK = {
    "ECO:0000269",  # experimental evidence used in manual assertion
    "ECO:0000314",  # direct assay evidence used in manual assertion
    "ECO:0000315",  # mutant phenotype evidence used in manual assertion
    "ECO:0000316",  # genetic interaction evidence used in manual assertion
    "ECO:0000353",  # physical interaction evidence used in manual assertion
}

# Conjunto activo; main() lo sustituye por el derivado de la ontología.
ROBUST_ECO_CODES = set(ROBUST_ECO_CODES_FALLBACK)

# Alias/sinónimos del nombre del receptor. Ampliar la query con estos nombres
# (en vez de usar solo el símbolo del gen) aumenta mucho el recall, porque
# muchos artículos se refieren al receptor por su nombre completo y no por
# el símbolo HGNC.
GENE_ALIASES = {
    "FSHR": ["FSHR", "FSH receptor", "follicle-stimulating hormone receptor", "follitropin receptor"],
    "ADRB2": ["ADRB2", "beta-2 adrenergic receptor", "beta2-adrenergic receptor", "beta 2 adrenoceptor", "beta-2 adrenoceptor"],
    "TSHR": ["TSHR", "TSH receptor", "thyroid-stimulating hormone receptor", "thyrotropin receptor"]
}

GENE_CACHE = {}

# Ventana mínima entre llamadas a NCBI E-utilities sin API key (límite: 3 req/s).
NCBI_MIN_INTERVAL = 0.34
_last_ncbi_call = [0.0]


def _ncbi_throttle():
    elapsed = time.monotonic() - _last_ncbi_call[0]
    if elapsed < NCBI_MIN_INTERVAL:
        time.sleep(NCBI_MIN_INTERVAL - elapsed)
    _last_ncbi_call[0] = time.monotonic()


# =============================================================================
# UTILIDADES VECTORIALES Y BIOLÓGICAS
# =============================================================================
def parse_vector(val):
    if isinstance(val, (list, np.ndarray)):
        return np.array(val, dtype=np.float32)
    if isinstance(val, str):
        val = val.strip()
        if val.startswith('[') and val.endswith(']'):
            try:
                return np.array(ast.literal_eval(val), dtype=np.float32)
            except Exception:
                return np.fromstring(val.strip('[]'), sep=',', dtype=np.float32)
        return np.fromstring(val, sep=',', dtype=np.float32)
    raise ValueError(f"Formato no reconocido para vector: {type(val)}")


def get_gene_from_uniprot_api(protein_id: str) -> str:
    clean_id = str(protein_id).split('-')[0].strip()
    if clean_id in GENE_CACHE:
        return GENE_CACHE[clean_id]

    url = f"https://rest.uniprot.org/uniprotkb/{clean_id}.json"
    try:
        r = requests.get(url, timeout=3.0)
        if r.ok:
            data = r.json()
            genes = data.get("genes", [])
            if genes and "geneName" in genes[0]:
                gene_symbol = genes[0]["geneName"]["value"]
                GENE_CACHE[clean_id] = gene_symbol
                return gene_symbol
    except Exception:
        pass

    GENE_CACHE[clean_id] = clean_id
    return clean_id

def resolve_gene_and_accession(row: pd.Series, file_input: str) -> tuple:
    # 1. Intentar obtener el símbolo del gen de las columnas
    gene = None

    # 2. Intentar obtener el ID / Accession
    raw_id = str(row.get("UniProtID", Path(file_input).stem.split("_")[0])).split("-")[0].strip()

    # Si raw_id ya es un símbolo de gen conocido (ej. "ADRB2")
    if raw_id.upper() in GENE_TO_UNIPROT:
        gene = raw_id.upper()
        accession = GENE_TO_UNIPROT[gene]
        return gene, accession

    # Si raw_id es un accession conocido de UniProt (ej. "P07550")
    if raw_id in UNIPROT_TO_GENE:
        accession = raw_id
        gene = UNIPROT_TO_GENE[accession] if not gene else gene
        return gene, accession

    # Si tenemos el gen pero no el accession, consultarlo en UniProt
    if gene and not raw_id.startswith("P"):
        url = f"https://rest.uniprot.org/uniprotkb/search?query=gene:{gene}+AND+organism_id:9606+AND+reviewed:true&fields=accession&format=json&size=1"
        try:
            r = requests.get(url, timeout=3.0)
            if r.ok:
                results = r.json().get("results", [])
                if results:
                    accession = results[0]["primaryAccession"]
                    return gene, accession
        except Exception:
            pass
        return gene, raw_id

    # Fallback: consultar el raw_id como accession directo
    resolved_gene = get_gene_from_uniprot_api(raw_id)
    return resolved_gene, raw_id

def get_mutation_synonyms(mutation: str) -> list:
    """
    Genera las variantes de nomenclatura más habituales en literatura para
    una mutación dada, cubriendo notación de 1 letra, 3 letras y HGVS (p.).
    A diferencia de la versión anterior, nunca descarta la mutación si no
    matchea el patrón estricto de sustitución simple: siempre devuelve al
    menos la mutación original y una variante con prefijo "p.".
    """
    syns = {mutation}

    # Sustitución simple en notación de 1 letra, p.ej. "A123V"
    m1 = re.match(r'^([A-Za-z])(\d+)([A-Za-z])$', mutation)
    # Sustitución simple en notación de 3 letras, p.ej. "Ala123Val"
    m3 = re.match(r'^([A-Za-z]{3})(\d+)([A-Za-z]{3})$', mutation)
    # Notación HGVS ya presente, p.ej. "p.A123V" o "p.Ala123Val"
    mhgvs = re.match(r'^p\.\(?([A-Za-z]{1,3})(\d+)([A-Za-z]{1,3})\)?$', mutation, re.IGNORECASE)

    wt = pos = mut = None
    if m1:
        wt, pos, mut = m1.group(1).upper(), m1.group(2), m1.group(3).upper()
    elif m3:
        wt3_raw, pos, mut3_raw = m3.groups()
        wt = aa3_to_1(wt3_raw)
        mut = aa3_to_1(mut3_raw)
    elif mhgvs:
        wt_raw, pos, mut_raw = mhgvs.groups()
        wt = wt_raw.upper() if len(wt_raw) == 1 else aa3_to_1(wt_raw)
        mut = mut_raw.upper() if len(mut_raw) == 1 else aa3_to_1(mut_raw)

    if wt and mut and pos:
        # .capitalize() here preserves the literature/HGVS mixed-case convention
        # ("Ala123Val") these search-synonym strings need, independent of
        # constants.py's own canonical uppercase storage ("ALA").
        wt3 = (aa1_to_3(wt) or wt).capitalize()
        mut3 = (aa1_to_3(mut) or mut).capitalize()
        syns.update([
            f"{wt}{pos}{mut}",
            f"{wt3}{pos}{mut3}",
            f"{wt}{pos}->{mut}",
            f"{wt}->{mut}{pos}",
            f"{wt3}-{pos}-{mut3}",
            f"p.{wt}{pos}{mut}",
            f"p.{wt3}{pos}{mut3}",
            f"p.({wt3}{pos}{mut3})",
        ])
    else:
        # No se pudo parsear (deleción, inserción, frameshift, etc.):
        # al menos probamos con y sin el prefijo HGVS "p."
        syns.add(f"p.{mutation}")
        syns.add(mutation.replace("p.", "").replace("(", "").replace(")", ""))

    return [s for s in syns if s]

def load_robust_eco_codes(obo_path: str) -> set:
    """
    Devuelve los códigos ECO que descienden (cierre transitivo de is_a) a la
    vez de ECO_EXPERIMENTAL_ROOT y ECO_MANUAL_ROOT. La versión publicada de
    eco.obo ya incluye los is_a inferidos por el razonador, así que basta con
    recorrer is_a. Si el archivo no existe se descarga; si algo falla se usa
    la lista fija ROBUST_ECO_CODES_FALLBACK.
    """
    path = Path(obo_path)
    try:
        if not path.exists():
            print(f"Descargando ECO desde {ECO_OBO_URL} -> {path}")
            r = requests.get(ECO_OBO_URL, timeout=60)
            r.raise_for_status()
            path.write_bytes(r.content)

        parents = {}
        obsolete = set()
        term_id = None
        in_term = False
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("["):
                    term_id = None
                    in_term = line == "[Term]"
                elif in_term and line.startswith("id: "):
                    term_id = line[4:].strip()
                    parents.setdefault(term_id, set())
                elif term_id and line.startswith("is_a: "):
                    # "is_a: ECO:0000352 {is_inferred="true"} ! evidence used in ..."
                    parents[term_id].add(line[6:].split()[0])
                elif term_id and line == "is_obsolete: true":
                    obsolete.add(term_id)

        ancestor_cache = {}

        def ancestors(t):
            if t not in ancestor_cache:
                ancestor_cache[t] = set()  # protege frente a ciclos
                acc = set()
                for p in parents.get(t, ()):
                    acc.add(p)
                    acc |= ancestors(p)
                ancestor_cache[t] = acc
            return ancestor_cache[t]

        codes = set()
        for t in parents:
            if t in obsolete or not t.startswith("ECO:"):
                continue
            anc = ancestors(t) | {t}
            if ECO_EXPERIMENTAL_ROOT in anc and ECO_MANUAL_ROOT in anc:
                codes.add(t)

        if not codes:
            raise ValueError("no se encontró ningún término bajo ambas raíces")
        print(f"ECO: {len(codes)} códigos de evidencia experimental con curación manual (desde {path})")
        return codes
    except Exception as e:
        print(f"[Aviso] No se pudo usar {path} ({e}); se usa la lista fija de códigos ECO robustos.")
        return set(ROBUST_ECO_CODES_FALLBACK)


UNIPROT_MUTATION_CACHE = {}

def _empty_evidence_entry() -> dict:
    return {"pmids": set(), "robust_pmids": set(), "eco_codes": set(),
            "sources": set(), "robust_descriptions": set()}


def _add_evidences(entry: dict, evidences: list) -> bool:
    """Acumula PMIDs y códigos ECO en la entrada. Devuelve True si alguna
    evidencia es robusta (código ECO en ROBUST_ECO_CODES citado en PubMed)."""
    robust = False
    for ev in evidences:
        code = str(ev.get("code", "")).strip()
        if code:
            entry["eco_codes"].add(code)
        src = ev.get("source", {})
        if str(src.get("name", "")).lower() == "pubmed" and src.get("id"):
            pmid = str(src.get("id")).strip()
            entry["pmids"].add(pmid)
            if code in ROBUST_ECO_CODES:
                entry["robust_pmids"].add(pmid)
                robust = True
    return robust


def get_uniprot_variations_for_accession(accession: str) -> dict:
    """
    Descarga una sola vez todas las mutaciones del receptor (variantes naturales
    y mutagénesis dirigida de UniProt) y las indexa por nomenclatura. Cada
    entrada guarda todos los PMIDs, los PMIDs respaldados por un código ECO
    robusto, los códigos ECO observados, las fuentes ("variant"/"mutagenesis")
    y el efecto curado de los experimentos de mutagénesis con evidencia robusta:
        {"A189V": {"pmids": [...], "robust_pmids": [...], "eco_codes": [...],
                   "sources": [...], "robust_descriptions": [...]}}
    """
    if accession in UNIPROT_MUTATION_CACHE:
        return UNIPROT_MUTATION_CACHE[accession]

    mut_to_evidence = {}

    # 1. Variantes naturales
    url = f"https://www.ebi.ac.uk/proteins/api/variation/{accession}"
    try:
        r = requests.get(url, headers={"Accept": "application/json"}, timeout=10)
        if r.ok:
            data = r.json()
            features = data.get("features", [])
            for feat in features:
                # Extraer mutación (ej. wildType: A, mutatedType: V, begin: 189 -> A189V)
                wt = feat.get("wildType", "")
                mut = feat.get("mutatedType", "")
                pos = feat.get("begin", "")

                if wt and mut and pos:
                    mut_key = f"{wt}{pos}{mut}"
                    entry = mut_to_evidence.setdefault(mut_key, _empty_evidence_entry())
                    entry["sources"].add("variant")

                    # Evidencias en el nivel raíz del feature y dentro de associations
                    evidences = list(feat.get("evidences", []))
                    for assoc in feat.get("association", []):
                        evidences.extend(assoc.get("evidences", []))
                    _add_evidences(entry, evidences)
    except Exception as e:
        print(f"[Aviso] No se pudieron precargar mutaciones UniProt para {accession}: {e}")

    # 2. Mutagénesis dirigida (features MUTAGEN). La API no da el residuo
    #    silvestre, así que se toma de la secuencia canónica. Solo se indexan
    #    sustituciones de un único residuo; los mutantes múltiples o de rango
    #    (p.ej. 385-387 -> EDE) no son comparables con una nomenclatura simple.
    url = f"https://www.ebi.ac.uk/proteins/api/features/{accession}?types=MUTAGEN"
    try:
        r = requests.get(url, headers={"Accept": "application/json"}, timeout=10)
        if r.ok:
            data = r.json()
            sequence = data.get("sequence", "") or ""
            for feat in data.get("features", []):
                begin, end = str(feat.get("begin", "")), str(feat.get("end", ""))
                mut = str(feat.get("alternativeSequence", "") or "").upper()
                if begin != end or not begin.isdigit() or len(mut) != 1 or not mut.isalpha():
                    continue
                pos = int(begin)
                if pos < 1 or pos > len(sequence):
                    continue
                wt = sequence[pos - 1].upper()

                entry = mut_to_evidence.setdefault(f"{wt}{pos}{mut}", _empty_evidence_entry())
                entry["sources"].add("mutagenesis")
                if _add_evidences(entry, feat.get("evidences", [])):
                    desc = str(feat.get("description", "") or "").strip()
                    if desc:
                        entry["robust_descriptions"].add(desc)
    except Exception as e:
        print(f"[Aviso] No se pudo precargar la mutagénesis UniProt para {accession}: {e}")

    mut_to_evidence = {
        k: {field: sorted(vals) for field, vals in v.items()}
        for k, v in mut_to_evidence.items() if v["pmids"]
    }
    UNIPROT_MUTATION_CACHE[accession] = mut_to_evidence
    return mut_to_evidence


def lookup_uniprot_evidence(accession: str, mutation: str) -> dict:
    """Busca la mutación en el índice de UniProt probando todos sus sinónimos
    (p.ej. "Ala189Val" o "p.A189V" se resuelven a la clave "A189V")."""
    uniprot_map = get_uniprot_variations_for_accession(accession)
    for syn in [mutation] + get_mutation_synonyms(mutation):
        if syn in uniprot_map:
            return uniprot_map[syn]
    return {field: [] for field in _empty_evidence_entry()}


def _esearch(db: str, term: str, retmax: int, sort: str = "relevance") -> list:
    _ncbi_throttle()
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {
        "db": db,
        "term": term,
        "retmode": "json",
        "retmax": retmax,
        "sort": sort,
        "email": "pipeline@research.org"
    }
    try:
        r = requests.get(url, params=params, timeout=8)
        if r.ok:
            return r.json().get("esearchresult", {}).get("idlist", [])
    except Exception:
        pass
    return []


def _pmc_ids_to_pmids(pmc_ids: list) -> list:
    """Convierte IDs de PMC (hits de texto completo) a PMIDs vía elink, para
    poder recuperar después el abstract correspondiente con efetch/pubmed."""
    if not pmc_ids:
        return []
    _ncbi_throttle()
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
    params = {
        "dbfrom": "pmc",
        "db": "pubmed",
        "id": ",".join(pmc_ids),
        "retmode": "json",
        "email": "pipeline@research.org"
    }
    pmids = []
    try:
        r = requests.get(url, params=params, timeout=8)
        if r.ok:
            linksets = r.json().get("linksets", [])
            for ls in linksets:
                for linksetdb in ls.get("linksetdbs", []):
                    pmids.extend(linksetdb.get("links", []))
    except Exception:
        pass
    return [str(p) for p in pmids]


def search_pubmed_pmc(gene: str, clean_id: str, mutation: str, max_articles: int = 15) -> tuple:
    # 1. PMIDs directos desde la caché de UniProt para ESTA mutación concreta
    api_pmids = lookup_uniprot_evidence(clean_id, mutation)["pmids"]

    # 2. Construir la query ampliando el gen con sus alias/nombres completos
    #    (muchos artículos citan "FSH receptor" y no "FSHR", por ejemplo) y
    #    generando más sinónimos de la mutación.
    gene_terms = GENE_ALIASES.get(gene, [gene])
    gene_query = " OR ".join(f'"{g}"' for g in gene_terms)
    synonyms = get_mutation_synonyms(mutation)
    mut_query = " OR ".join([f'"{s}"' for s in synonyms])
    term_str = f"({gene_query}) AND ({mut_query})"

    pubmed_pmids = _esearch("pubmed", term_str, retmax=max_articles)

    # 3. Búsqueda complementaria en PMC (texto completo). Muchas mutaciones
    #    solo se mencionan en resultados/tablas del cuerpo del artículo y
    #    nunca aparecen en el abstract, así que el buscador de solo-abstracts
    #    (pubmed) las pierde. Aquí buscamos en PMC y traemos de vuelta los
    #    PMIDs equivalentes para poder recuperar sus abstracts.
    pmc_hits = _esearch("pmc", term_str, retmax=max_articles)
    pmc_pmids = _pmc_ids_to_pmids(pmc_hits)

    # 4. Si la búsqueda estricta (gen AND mutación) no dio nada, relajar:
    #    permitir que la mutación aparezca junto a cualquier alias del gen,
    #    sin exigir todas las palabras del nombre completo (más recall, más
    #    riesgo de falsos positivos, pero luego el LLM filtra el fenotipo).
    if not pubmed_pmids and not pmc_pmids:
        relaxed_term = f"({gene}) AND ({mut_query})"
        pubmed_pmids = _esearch("pubmed", relaxed_term, retmax=max_articles)

    # Combinar PMIDs únicos específicos de ESTA mutación
    all_pmids = list(dict.fromkeys(
        list(pubmed_pmids) + list(pmc_pmids) + list(api_pmids)
    ))[:max_articles]

    if not all_pmids:
        return "", []

    # 5. Descargar los abstracts de los papers específicos de la mutación
    _ncbi_throttle()
    efetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    fetch_params = {
        "db": "pubmed",
        "id": ",".join(all_pmids),
        "retmode": "xml",
        "email": "pipeline@research.org"
    }

    abstracts = []
    try:
        r_fetch = requests.get(efetch_url, params=fetch_params, timeout=12)
        if r_fetch.ok:
            root = ET.fromstring(r_fetch.content)
            for article in root.findall(".//PubmedArticle"):
                nodes = article.findall(".//AbstractText")
                text = " ".join([n.text for n in nodes if n.text])
                if text:
                    abstracts.append(text)
    except Exception:
        pass

    return " \n ".join(abstracts), all_pmids

# =============================================================================
# ENSEMBLE LLM CALIBRADO CON KEYWORDS (SOFT VOTING)
# =============================================================================
class LLMEnsembleVoting:
    def __init__(self, device: str = "cpu"):
        dev = 0 if device == "cuda" else -1
        print("Cargando DeBERTa-v3-large...")
        self.deberta = pipeline("zero-shot-classification", model="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", device=dev)
        print("Cargando BART-large...")
        self.bart = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=dev)
        print("Cargando RoBERTa-large...")
        self.roberta = pipeline("zero-shot-classification", model="FacebookAI/roberta-large-mnli", device=dev)
        self.models = [self.deberta, self.bart, self.roberta]

    def ensemble_vote(self, text: str):
        if not text or len(text.strip()) < 30:
            return "unknown", 0.0

        text_lower = text.lower()

        # 1. Conteo de keywords biomédicas
        kw_scores = {cat: 0 for cat in TAXONOMY_KEYWORDS}
        for cat, kw_list in TAXONOMY_KEYWORDS.items():
            for kw in kw_list:
                if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
                    kw_scores[cat] += 1

        # Si solo tiene menciones de incertidumbre, se queda como unknown (no descrita)
        if kw_scores["unknown"] > 0 and sum(kw_scores[c] for c in SEED_CLASSES) == 0:
            return "unknown", 0.0

        # 2. Inferencia Zero-Shot (Soft Voting) sobre las clases funcionales
        sample = text[:1800]
        votes = {cat: 0.0 for cat in LABEL_TO_CLASS.values()}
        total_weight = 0.0

        for model in self.models:
            try:
                res = model(
                    sample,
                    candidate_labels=CANDIDATE_LABELS,
                    hypothesis_template="The biological effect of this mutation in the receptor is {}.",
                    multi_label=False
                )
                for label, score in zip(res["labels"], res["scores"]):
                    internal_cat = LABEL_TO_CLASS[label]
                    votes[internal_cat] += score
                    total_weight += score
            except Exception:
                continue

        if total_weight == 0.0:
            return "unknown", 0.0

        # 3. Fusión de probabilidades con priors de keywords
        probs = {cat: votes[cat] / total_weight for cat in votes}
        for cat in SEED_CLASSES:
            count = kw_scores.get(cat, 0)
            if count > 0:
                probs[cat] *= (1.0 + 0.25 * min(count, 4))

        best_effect = max(probs, key=probs.get)
        confidence = probs[best_effect] / sum(probs.values())

        # Si la confianza es baja (< 0.35 para 4 clases), no forzamos etiqueta: queda NO descrita
        if confidence < 0.35:
            return "unknown", float(confidence)

        return best_effect, float(confidence)


# =============================================================================
# SCORE BY PROXIMITY EN EL ESPACIO DE CONCEPTOS (k-NN)
# =============================================================================
def assign_non_described_by_concept_space(df: pd.DataFrame, X_concepts_norm: np.ndarray, n_neighbors: int = 15) -> pd.DataFrame:
    """
    Imputa el fenotipo funcional a las variantes no descritas usando
    únicamente como anclas las mutaciones descritas con clase biológica definida.
    """
    described_mask = (df["is_described"] == True) & (df["described_effect"].isin(SEED_CLASSES))
    non_described_mask = ~described_mask

    n_desc = int(described_mask.sum())
    n_nondesc = int(non_described_mask.sum())
    print(f"\n[Concept Space k-NN] Mutaciones descritas (seed funcional): {n_desc} | A inferir por proximidad: {n_nondesc}")

    if n_desc == 0:
        raise ValueError("No se encontraron mutaciones descritas con fenotipo funcional para propagar.")

    # 1. Ajustar el k-NN sobre las mutaciones descritas en la esfera L2
    X_described = X_concepts_norm[described_mask]
    described_effects = df.loc[described_mask, "described_effect"].values

    k = min(n_neighbors, n_desc)
    knn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    knn.fit(X_described)

    # 2. Consultar vecindario para las mutaciones no descritas
    X_non_desc = X_concepts_norm[non_described_mask]
    distances, indices = knn.kneighbors(X_non_desc)
    non_desc_indices = df[non_described_mask].index

    # 3. Asignación mediante voto ponderado por proximidad angular
    for i, orig_idx in enumerate(non_desc_indices):
        neighbor_dists = distances[i]
        neighbor_effs = described_effects[indices[i]]

        # Similitud en la hiperesfera
        weights = 1.0 / (1.0 + neighbor_dists)

        class_weights = {c: 0.0 for c in SEED_CLASSES}
        for eff, w in zip(neighbor_effs, weights):
            class_weights[eff] += w

        total_w = sum(class_weights.values())
        best_effect = max(class_weights, key=class_weights.get)
        proximity_score = class_weights[best_effect] / total_w if total_w > 0 else 0.0

        df.loc[orig_idx, "predicted_effect"] = best_effect
        df.loc[orig_idx, "score_by_proximity"] = float(proximity_score)

    return df


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Validación funcional de clusters con propagación de fenotipos en concept space")
    parser.add_argument("-i", "--input", default="test_df_clusters.csv", help="Archivo con clusters y vectores de conceptos")
    parser.add_argument("-o", "--output", default="results_validation", help="Directorio de salida")
    parser.add_argument("-k", "--neighbors", default=15, type=int, help="Número de vecinos para concept space k-NN")
    parser.add_argument("-t", "--threshold", default=0.65, type=float, help="Umbral de proximidad para contingencia final")
    parser.add_argument("-d", "--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("-m", "--max-articles", default=15, type=int, help="Máximo de artículos (PMIDs) a recuperar por mutación")
    parser.add_argument("--eco-obo", default="eco.obo", help="Ruta a eco.obo (se descarga si no existe)")
    args = parser.parse_args()

    global ROBUST_ECO_CODES
    ROBUST_ECO_CODES = load_robust_eco_codes(args.eco_obo)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    contingency_dir = out_dir / "contingency_tables"
    contingency_dir.mkdir(parents=True, exist_ok=True)

    print(f"Cargando dataset: {args.input}")
    df = pd.read_pickle(args.input) if str(args.input).endswith(".pkl") else pd.read_csv(args.input)
    df_eval = df.copy()

    if "vector_conceptos" not in df_eval.columns:
        raise KeyError("La columna 'vector_conceptos' es requerida para el k-NN en el espacio de conceptos.")

    print("Extrayendo y normalizando L2 la matriz de conceptos...")

    # Pipeline de preprocesamiento utilizado en el clustering: StandardScaler + Normalización L2
    X_concepts = np.vstack(df_eval["vector_conceptos"].apply(parse_vector))
    scaler = StandardScaler()
    X_concepts_scaled = scaler.fit_transform(X_concepts)
    X_concepts_norm = normalize(X_concepts_scaled, norm="l2", axis=1)

    nom_col = "nomenclatura" if "nomenclatura" in df_eval.columns else "Nomenclature"
    ensemble = LLMEnsembleVoting(device=args.device)

    # Inicializar columnas de resultados de PubMed + LLM
    described_effects = []
    soft_confidences = []
    pmid_records = []
    is_described_flags = []
    resolved_genes = []
    evidence_levels = []
    robust_pmid_records = []
    eco_code_records = []
    source_records = []
    curated_effect_records = []

    print(f"\nProcesando {len(df_eval)} mutaciones con PubMed + LLMs...")
    for idx, row in df_eval.iterrows():
        nom = str(row[nom_col]).strip()
        gene, clean_id = resolve_gene_and_accession(row, args.input)
        resolved_genes.append(gene)

        lit_text, pmids = search_pubmed_pmc(gene, clean_id, nom, max_articles=args.max_articles)
        pmid_records.append(";".join(pmids))

        uniprot_ev = lookup_uniprot_evidence(clean_id, nom)
        has_robust = len(uniprot_ev["robust_pmids"]) > 0
        robust_pmid_records.append(";".join(uniprot_ev["robust_pmids"]))
        eco_code_records.append(";".join(uniprot_ev["eco_codes"]))
        evidence_levels.append("robust" if has_robust else ("weak" if pmids else "none"))
        source_records.append(";".join(uniprot_ev["sources"]))
        curated_effect_records.append(" | ".join(uniprot_ev["robust_descriptions"]))

        # El efecto curado de la mutagénesis (validado experimentalmente) va al
        # principio del texto para que quede dentro de la ventana que lee el LLM.
        if uniprot_ev["robust_descriptions"]:
            curated = " ".join(
                f"UniProt curated mutagenesis effect of {nom}: {d}"
                for d in uniprot_ev["robust_descriptions"]
            )
            lit_text = f"{curated} \n {lit_text}"

        # Mutación descrita (ground truth) SOLO si tiene evidencia ECO robusta en
        # UniProt, papers recuperados y el LLM extrae un fenotipo funcional claro.
        # Las variantes con evidencia débil se tratan como no descritas y se
        # imputan por k-NN.
        if has_robust and len(pmids) > 0 and len(lit_text.strip()) >= 30:
            effect, conf = ensemble.ensemble_vote(lit_text)
            if effect in SEED_CLASSES:
                is_described_flags.append(True)
                described_effects.append(effect)
                soft_confidences.append(conf)
            else:
                is_described_flags.append(False)
                described_effects.append(None)
                soft_confidences.append(0.0)
        else:
            is_described_flags.append(False)
            described_effects.append(None)
            soft_confidences.append(0.0)

        if (idx + 1) % 50 == 0 or (idx + 1) == len(df_eval):
            print(f"Progreso: {idx + 1}/{len(df_eval)} mutaciones analizadas.")

    df_eval["Resolved_Gene"] = resolved_genes
    df_eval["PMIDs"] = pmid_records
    df_eval["Robust_PMIDs"] = robust_pmid_records
    df_eval["ECO_codes"] = eco_code_records
    df_eval["evidence_level"] = evidence_levels
    df_eval["UniProt_sources"] = source_records
    df_eval["UniProt_curated_effect"] = curated_effect_records
    df_eval["is_described"] = is_described_flags
    df_eval["described_effect"] = described_effects
    df_eval["llm_confidence"] = soft_confidences

    print("\nNivel de evidencia:", df_eval["evidence_level"].value_counts().to_dict())
    print(f"Ground truth (evidencia robusta + fenotipo claro): {int(df_eval['is_described'].sum())}")

    # Inicializar columnas de predicción: las descritas conservan su fenotipo experimental
    df_eval["predicted_effect"] = df_eval["described_effect"]
    df_eval["score_by_proximity"] = np.nan

    # Asignar a las NO descritas mediante k-NN en el espacio de conceptos
    df_eval = assign_non_described_by_concept_space(
        df=df_eval,
        X_concepts_norm=X_concepts_norm,
        n_neighbors=args.neighbors
    )

    # Exportar resultados completos
    results_csv = out_dir / "validation_results.csv"
    df_eval.to_csv(results_csv, index=False)
    print(f"\nResultados completos exportados a: {results_csv}")

    # =========================================================================
    # TABLAS DE CONTINGENCIA Y MÉTRICAS
    # =========================================================================
    cluster_cols = sorted([c for c in df_eval.columns if 'cluster' in c.lower()])

    # Filtrar por umbral de proximidad o presencia en literatura
    df_filtered = df_eval[(df_eval["is_described"] == True) | (df_eval["score_by_proximity"] >= args.threshold)]
    print(f"\nEvaluando contingencia sobre {len(df_filtered)} mutaciones (Descritas + score >= {args.threshold})...")

    all_counts = []
    all_normalized = []
    metrics_list = []

    for col in cluster_cols:
        # Frecuencias absolutas
        ct_counts = pd.crosstab(
            df_filtered[col],
            df_filtered["predicted_effect"],
            rownames=["Cluster_ID"],
            colnames=["Predicted_Effect"],
            margins=True,
            margins_name="Total"
        ).reset_index()
        ct_counts.insert(0, "K_Resolution", col)
        all_counts.append(ct_counts)

        # Frecuencias normalizadas por columna
        ct_col = pd.crosstab(
            df_filtered[col],
            df_filtered["predicted_effect"],
            rownames=["Cluster_ID"],
            colnames=["Predicted_Effect"],
            normalize="columns",
            margins=True,
            margins_name="Total"
        ).round(4).reset_index()
        ct_col.insert(0, "K_Resolution", col)
        all_normalized.append(ct_col)

        # ARI y NMI
        if df_filtered[col].nunique() > 1:
            ari = adjusted_rand_score(df_filtered["predicted_effect"], df_filtered[col])
            nmi = normalized_mutual_info_score(df_filtered["predicted_effect"], df_filtered[col])

            desc_df = df_filtered[df_filtered["is_described"] == True]
            ari_desc = adjusted_rand_score(desc_df["described_effect"], desc_df[col]) if len(desc_df) > 0 else np.nan
            nmi_desc = normalized_mutual_info_score(desc_df["described_effect"], desc_df[col]) if len(desc_df) > 0 else np.nan

            metrics_list.append({
                "Cluster_Column": col,
                "Samples_Evaluated": len(df_filtered),
                "Described_Samples": len(desc_df),
                "ARI_Total": float(ari),
                "NMI_Total": float(nmi),
                "ARI_Described_Only": float(ari_desc),
                "NMI_Described_Only": float(nmi_desc)
            })

    # Guardar tablas consolidadas
    if all_counts:
        pd.concat(all_counts, ignore_index=True).to_csv(contingency_dir / "Contingency_all_K_counts.csv", index=False)
    if all_normalized:
        pd.concat(all_normalized, ignore_index=True).to_csv(contingency_dir / "Contingency_all_K_by_column.csv", index=False)
    if metrics_list:
        pd.DataFrame(metrics_list).to_csv(out_dir / "clustering_metrics.csv", index=False)
        print(f"Métricas y tablas consolidadas guardadas en: {out_dir}")


if __name__ == "__main__":
    main()
