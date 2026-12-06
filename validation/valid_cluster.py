#!/usr/bin/env python3
"""
valid_cluster.py
===========================================================================
Pipeline para la validación funcional de clusters de SenseBERT:
1. Separar mutaciones descritas vs. no descritas. Solo son ground truth las
   mutaciones con evidencia CURADA: UniProt con código ECO experimental de
   curación manual (ver ROBUST_ECO_CODES) o mutagénesis curada en GPCRdb.
   Los textos salen de PubMed (abstracts) y PMC (texto completo), y solo se
   conservan las frases que nombran la mutación.
2. Etiqueta funcional: por reglas sobre las medidas cuantitativas de GPCRdb
   (expresión, actividad basal, cambio de respuesta) si las hay; si no, soft
   voting calibrado de 3 modelos NLI sobre esas frases.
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

NLI_HYPOTHESIS = "The biological effect of this mutation in the receptor is {}."

# Premisas sin contenido para la calibración contextual (Zhao et al., 2021): la probabilidad
# que cada modelo da a cada etiqueta con ellas es su sesgo a priori, y se divide por ella.
CONTENT_FREE_PREMISES = ["N/A", "The receptor.", "This mutation was studied."]


def _build_keyword_pattern():
    """Un único regex con todas las keywords, de la más larga a la más corta. finditer devuelve
    coincidencias sin solapamiento, así que una frase cuenta una sola vez y para su keyword más
    larga ("constitutively activating mutation" ya no suma también "activating mutation")."""
    kw_to_cat = {}
    for cat, kws in TAXONOMY_KEYWORDS.items():
        for kw in kws:
            kw_to_cat.setdefault(kw.lower(), cat)
    alternation = "|".join(re.escape(kw) for kw in sorted(kw_to_cat, key=len, reverse=True))
    return re.compile(r"\b(?:" + alternation + r")\b"), kw_to_cat


KEYWORD_PATTERN, KEYWORD_TO_CLASS = _build_keyword_pattern()


def count_keywords(text_lower: str) -> dict:
    counts = {cat: 0 for cat in TAXONOMY_KEYWORDS}
    for m in KEYWORD_PATTERN.finditer(text_lower):
        counts[KEYWORD_TO_CLASS[m.group(0)]] += 1
    return counts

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


# =============================================================================
# GPCRdb: MUTAGÉNESIS CURADA DE LA LITERATURA
# =============================================================================
# UniProt solo recoge unas pocas mutaciones por receptor con evidencia ECO
# experimental (21 variantes + 5 MUTAGEN para FSHR). GPCRdb cura a mano los
# experimentos de mutagénesis publicados en GPCRs (252 mutaciones de FSHR en
# 61 artículos), cada uno con su PMID y, cuando el artículo lo da, valores
# cuantitativos relativos al WT: expresión en membrana, actividad basal y
# cambio en la respuesta funcional o en la unión del ligando.
GPCRDB_MUTANTS_URL = "https://gpcrdb.org/services/mutants/{entry}/"
GPCRDB_CACHE = {}

# Umbrales para etiquetar por reglas a partir de los valores de GPCRdb.
# Expresión y actividad basal en % del WT; exp_fold_change es negativo si la
# respuesta del mutante cae (p.ej. -10 = 10 veces menor que el WT).
GPCRDB_BASAL_GAIN = 150.0      # actividad basal >= 150% del WT -> activación constitutiva
GPCRDB_LOW_EXPRESSION = 50.0   # expresión en membrana < 50% del WT -> defecto estructural/tráfico
GPCRDB_NORMAL_EXPRESSION = 70.0
GPCRDB_LOSS_FOLD = 5.0         # respuesta o unión >= 5 veces menor -> fallo de señalización
GPCRDB_NEUTRAL_FOLD = 2.0      # todas las medidas dentro de 2 veces del WT -> benigna


def _num(val) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def get_gpcrdb_mutations(gene: str) -> dict:
    """Descarga una vez los mutantes de GPCRdb del receptor y los indexa como
    "D567G" -> {"pmids": [...], "records": [...]}. GPCRdb usa 0 para "sin dato"."""
    entry = f"{str(gene).lower()}_human"
    if entry in GPCRDB_CACHE:
        return GPCRDB_CACHE[entry]
    by_mut = {}
    try:
        r = requests.get(GPCRDB_MUTANTS_URL.format(entry=entry), headers={"Accept": "application/json"}, timeout=30)
        if r.ok:
            for rec in r.json():
                key = f"{rec.get('mutation_from', '')}{rec.get('mutation_pos', '')}{rec.get('mutation_to', '')}"
                item = by_mut.setdefault(key, {"pmids": [], "records": []})
                item["records"].append(rec)
                pmid = str(rec.get("reference", "") or "").strip()
                if pmid.isdigit() and pmid not in item["pmids"]:
                    item["pmids"].append(pmid)
            print(f"GPCRdb {entry}: {len(by_mut)} mutaciones con datos experimentales")
        else:
            print(f"[Aviso] GPCRdb no devolvió datos para {entry} (HTTP {r.status_code})")
    except Exception as e:
        print(f"[Aviso] No se pudo consultar GPCRdb para {entry}: {e}")
    GPCRDB_CACHE[entry] = by_mut
    return by_mut


def lookup_gpcrdb(gene: str, mutation: str) -> dict:
    gpcrdb_map = get_gpcrdb_mutations(gene)
    for syn in [mutation] + get_mutation_synonyms(mutation):
        if syn in gpcrdb_map:
            return gpcrdb_map[syn]
    return {"pmids": [], "records": []}


def gpcrdb_rule_label(records: list):
    """Etiqueta funcional a partir de las medidas cuantitativas de GPCRdb, o None
    si no hay medidas o son ambiguas (entonces decide el NLI sobre el texto).
    Orden: activación constitutiva > defecto de expresión > pérdida de respuesta > benigna."""
    expr = [_num(r.get("opt_receptor_expression")) for r in records]
    expr = [v for v in expr if v > 0]
    basal = [_num(r.get("opt_basal_activity")) for r in records]
    basal = [v for v in basal if v > 0]
    folds = [_num(r.get("exp_fold_change")) for r in records if r.get("exp_func")]
    folds = [v for v in folds if v != 0]

    med_expr = float(np.median(expr)) if expr else None
    med_basal = float(np.median(basal)) if basal else None

    if med_basal is not None and med_basal >= GPCRDB_BASAL_GAIN:
        return "promiscous_activation"
    if med_expr is not None and med_expr < GPCRDB_LOW_EXPRESSION:
        return "structural_pathogenic"
    if folds and min(folds) <= -GPCRDB_LOSS_FOLD:
        return "signaling_failure"
    if (folds and all(abs(f) <= GPCRDB_NEUTRAL_FOLD for f in folds)
            and (med_expr is None or med_expr >= GPCRDB_NORMAL_EXPRESSION)):
        return "structural_benign"
    return None


# =============================================================================
# EXTRACCIÓN DE FRASES QUE MENCIONAN LA MUTACIÓN
# =============================================================================
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


def mutation_mention_pattern(mutation: str):
    syns = sorted(set(get_mutation_synonyms(mutation)), key=len, reverse=True)
    alternation = "|".join(re.escape(s) for s in syns)
    return re.compile(r"(?<![A-Za-z0-9])(?:" + alternation + r")(?![A-Za-z0-9])", re.IGNORECASE)


def extract_mutation_sentences(texts: list, mutation: str, context: int = 1, max_chars: int = 1800) -> str:
    """Devuelve solo las frases que nombran la mutación (más `context` frases a cada lado).
    Antes se pasaba al NLI el comienzo de todos los abstracts concatenados, que casi
    nunca hablan de la mutación concreta, sobre todo los hits de PMC, cuya mención está
    en el texto completo y no en el abstract."""
    pattern = mutation_mention_pattern(mutation)
    picked = []
    for text in texts:
        sentences = _SENTENCE_SPLIT.split(text)
        keep = set()
        for i, s in enumerate(sentences):
            if pattern.search(s):
                keep.update(range(max(0, i - context), min(len(sentences), i + context + 1)))
        if keep:
            picked.append(" ".join(sentences[i] for i in sorted(keep)))
    return " \n ".join(picked)[:max_chars]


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


def _elink(dbfrom: str, db: str, ids: list) -> list:
    """Convierte IDs entre bases de NCBI (pmc -> pubmed o pubmed -> pmc) vía elink."""
    if not ids:
        return []
    _ncbi_throttle()
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
    params = {
        "dbfrom": dbfrom,
        "db": db,
        "id": ",".join(ids),
        "retmode": "json",
        "email": "pipeline@research.org"
    }
    out = []
    try:
        r = requests.get(url, params=params, timeout=8)
        if r.ok:
            for ls in r.json().get("linksets", []):
                for linksetdb in ls.get("linksetdbs", []):
                    if linksetdb.get("linkname") in (f"{dbfrom}_{db}", None):
                        out.extend(linksetdb.get("links", []))
    except Exception:
        pass
    return list(dict.fromkeys(str(p) for p in out))


def _pmc_ids_to_pmids(pmc_ids: list) -> list:
    return _elink("pmc", "pubmed", pmc_ids)


def _fetch_pubmed_abstracts(pmids: list) -> list:
    if not pmids:
        return []
    _ncbi_throttle()
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "email": "pipeline@research.org"}
    abstracts = []
    try:
        r = requests.get(url, params=params, timeout=12)
        if r.ok:
            root = ET.fromstring(r.content)
            for article in root.findall(".//PubmedArticle"):
                title = " ".join(t.text or "" for t in article.findall(".//ArticleTitle"))
                text = " ".join("".join(n.itertext()) for n in article.findall(".//AbstractText"))
                if text.strip():
                    abstracts.append(f"{title} {text}".strip())
    except Exception:
        pass
    return abstracts


def _fetch_pmc_fulltexts(pmc_ids: list) -> list:
    """Texto completo de PMC (solo los artículos open access lo incluyen; del resto
    llega solo el front matter). Las mutaciones suelen citarse en resultados y
    figuras, no en el abstract."""
    if not pmc_ids:
        return []
    _ncbi_throttle()
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {"db": "pmc", "id": ",".join(pmc_ids), "retmode": "xml", "email": "pipeline@research.org"}
    texts = []
    try:
        r = requests.get(url, params=params, timeout=30)
        if r.ok:
            root = ET.fromstring(r.content)
            for article in root.findall(".//article"):
                paras = ["".join(p.itertext()) for p in article.iter() if p.tag in ("p", "title", "caption")]
                text = " ".join(t.strip() for t in paras if t and t.strip())
                if text:
                    texts.append(text)
    except Exception:
        pass
    return texts


def search_pubmed_pmc(gene: str, clean_id: str, mutation: str, max_articles: int = 15,
                      extra_pmids: list = None) -> tuple:
    """Devuelve (frases que nombran la mutación, PMIDs recuperados).
    Fuentes de PMIDs: UniProt y GPCRdb para esta mutación (enlace mutación-artículo
    curado) y búsqueda en PubMed (abstracts) y PMC (texto completo)."""
    # 1. PMIDs curados: UniProt + los que pase el llamador (GPCRdb)
    curated_pmids = list(lookup_uniprot_evidence(clean_id, mutation)["pmids"]) + list(extra_pmids or [])

    # 2. Query: alias del gen AND sinónimos de la mutación
    gene_terms = GENE_ALIASES.get(gene, [gene])
    gene_query = " OR ".join(f'"{g}"' for g in gene_terms)
    synonyms = get_mutation_synonyms(mutation)
    mut_query = " OR ".join([f'"{s}"' for s in synonyms])
    term_str = f"({gene_query}) AND ({mut_query})"

    pubmed_pmids = _esearch("pubmed", term_str, retmax=max_articles)

    # 3. PMC busca en el texto completo, donde se citan la mayoría de mutaciones
    pmc_hits = _esearch("pmc", term_str, retmax=max_articles)
    pmc_pmids = _pmc_ids_to_pmids(pmc_hits)

    all_pmids = list(dict.fromkeys(
        list(curated_pmids) + list(pubmed_pmids) + list(pmc_pmids)
    ))[:max_articles]

    if not all_pmids and not pmc_hits:
        return "", []

    # 4. Textos: abstracts de todos los PMIDs y texto completo de PMC de los hits y de
    #    los PMIDs curados que tengan versión en PMC
    abstracts = _fetch_pubmed_abstracts(all_pmids)
    pmc_ids = list(dict.fromkeys(list(pmc_hits) + _elink("pubmed", "pmc", curated_pmids)))[:max_articles]
    fulltexts = _fetch_pmc_fulltexts(pmc_ids)

    # 5. Solo las frases que nombran la mutación llegan al NLI
    return extract_mutation_sentences(abstracts + fulltexts, mutation), all_pmids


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
        self.model_names = ["deberta", "bart", "roberta"]

        # Sesgo a priori de cada modelo hacia cada etiqueta, medido con premisas sin contenido
        self.label_priors = []
        for name, model in zip(self.model_names, self.models):
            prior = {cat: 0.0 for cat in SEED_CLASSES}
            for premise in CONTENT_FREE_PREMISES:
                for cat, p in self._class_probs(model, premise).items():
                    prior[cat] += p / len(CONTENT_FREE_PREMISES)
            self.label_priors.append(prior)
            print(f"  Prior de {name} (premisa sin contenido): "
                  + ", ".join(f"{c}={p:.2f}" for c, p in prior.items()))

    @staticmethod
    def _class_probs(model, text: str) -> dict:
        res = model(text, candidate_labels=CANDIDATE_LABELS, hypothesis_template=NLI_HYPOTHESIS, multi_label=False)
        return {LABEL_TO_CLASS[label]: score for label, score in zip(res["labels"], res["scores"])}

    def ensemble_vote(self, text: str):
        """Devuelve (clase, confianza, detalles). detalles guarda las keywords contadas y las
        probabilidades del NLI ya calibradas, para diagnosticar qué componente decide la clase."""
        details = {}
        if not text or len(text.strip()) < 30:
            return "unknown", 0.0, details

        # 1. Conteo de keywords biomédicas (sin solapamientos)
        kw_scores = count_keywords(text.lower())
        details.update({f"kw_{cat}": n for cat, n in kw_scores.items()})

        # Si solo tiene menciones de incertidumbre, se queda como unknown (no descrita)
        if kw_scores["unknown"] > 0 and sum(kw_scores[c] for c in SEED_CLASSES) == 0:
            return "unknown", 0.0, details

        # 2. Zero-shot NLI con calibración contextual, y soft voting ponderado por la
        #    confianza de cada modelo (Algoritmo 1 del paper)
        sample = text[:1800]
        model_probs, model_conf = [], []
        for model, prior in zip(self.models, self.label_priors):
            try:
                raw = self._class_probs(model, sample)
            except Exception:
                continue
            cal = {cat: raw[cat] / max(prior[cat], 1e-6) for cat in SEED_CLASSES}
            z = sum(cal.values())
            cal = {cat: v / z for cat, v in cal.items()}
            model_probs.append(cal)
            model_conf.append(max(cal.values()))

        if not model_probs:
            return "unknown", 0.0, details

        weights = np.array(model_conf) / sum(model_conf)
        probs = {cat: float(sum(w * p[cat] for w, p in zip(weights, model_probs))) for cat in SEED_CLASSES}
        details.update({f"nli_{cat}": p for cat, p in probs.items()})

        # 3. Fusión de probabilidades con priors de keywords
        for cat in SEED_CLASSES:
            count = kw_scores.get(cat, 0)
            if count > 0:
                probs[cat] *= (1.0 + 0.25 * min(count, 4))

        best_effect = max(probs, key=probs.get)
        confidence = probs[best_effect] / sum(probs.values())
        details["nli_only_effect"] = max(SEED_CLASSES, key=lambda c: details[f"nli_{c}"])

        # Si la confianza es baja (< 0.35 para 4 clases), no forzamos etiqueta: queda NO descrita
        if confidence < 0.35:
            return "unknown", float(confidence), details

        return best_effect, float(confidence), details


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

    # Cada voto se divide por la frecuencia de su clase entre las semillas: sin esto, la clase
    # mayoritaria gana casi todos los votos de 15 vecinos y todas las imputaciones salen de ella.
    seed_counts = pd.Series(described_effects).value_counts()
    print("  Semillas por clase:", seed_counts.to_dict())
    class_balance = {c: 1.0 / seed_counts[c] for c in seed_counts.index}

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
            class_weights[eff] += w * class_balance[eff]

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
    parser.add_argument("--include-literature", action="store_true",
                        help="Contar también como descritas las mutaciones sin evidencia curada (UniProt/GPCRdb) "
                             "cuyas frases en la literatura dan una etiqueta clara")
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
    vote_details = []
    gpcrdb_pmid_records = []
    label_sources = []
    evidence_texts = []

    print(f"\nProcesando {len(df_eval)} mutaciones con PubMed + LLMs...")
    for idx, row in df_eval.iterrows():
        nom = str(row[nom_col]).strip()
        gene, clean_id = resolve_gene_and_accession(row, args.input)
        resolved_genes.append(gene)

        gpcrdb_ev = lookup_gpcrdb(gene, nom)
        rule_effect = gpcrdb_rule_label(gpcrdb_ev["records"])

        lit_text, pmids = search_pubmed_pmc(gene, clean_id, nom, max_articles=args.max_articles,
                                            extra_pmids=gpcrdb_ev["pmids"])
        pmid_records.append(";".join(pmids))
        gpcrdb_pmid_records.append(";".join(gpcrdb_ev["pmids"]))

        uniprot_ev = lookup_uniprot_evidence(clean_id, nom)
        has_robust = len(uniprot_ev["robust_pmids"]) > 0
        has_gpcrdb = len(gpcrdb_ev["pmids"]) > 0
        robust_pmid_records.append(";".join(uniprot_ev["robust_pmids"]))
        eco_code_records.append(";".join(uniprot_ev["eco_codes"]))
        if has_robust or has_gpcrdb:
            evidence_levels.append("curated")
        elif lit_text:
            evidence_levels.append("literature")  # frases que nombran la mutación, sin curación
        else:
            evidence_levels.append("weak" if pmids else "none")
        source_records.append(";".join(list(uniprot_ev["sources"]) + (["gpcrdb"] if has_gpcrdb else [])))
        curated_effect_records.append(" | ".join(uniprot_ev["robust_descriptions"]))

        # El efecto curado de la mutagénesis (validado experimentalmente) va al
        # principio del texto para que quede dentro de la ventana que lee el LLM.
        if uniprot_ev["robust_descriptions"]:
            curated = " ".join(
                f"UniProt curated mutagenesis effect of {nom}: {d}"
                for d in uniprot_ev["robust_descriptions"]
            )
            lit_text = f"{curated} \n {lit_text}"

        # Mutación descrita (ground truth) si tiene evidencia curada (UniProt con ECO
        # robusto o GPCRdb) y una etiqueta funcional clara:
        #   1. por reglas sobre las medidas cuantitativas de GPCRdb, si las hay;
        #   2. si no, por el NLI sobre las frases que nombran la mutación.
        # Con --include-literature también cuentan las mutaciones sin curación cuyas
        # frases en la literatura dan una etiqueta clara (más recall, más ruido).
        details = {}
        effect, conf, label_source = None, 0.0, ""
        eligible = has_robust or has_gpcrdb or (args.include_literature and bool(lit_text))
        if eligible and rule_effect is not None:
            effect, conf, label_source = rule_effect, 1.0, "gpcrdb_rule"
        elif eligible and len(lit_text.strip()) >= 30:
            nli_effect, nli_conf, details = ensemble.ensemble_vote(lit_text)
            if nli_effect in SEED_CLASSES:
                effect, conf, label_source = nli_effect, nli_conf, "nli"
        # Diagnóstico: lo que diría la regla aunque el NLI decida, y viceversa
        details["gpcrdb_rule_effect"] = rule_effect
        is_described_flags.append(effect is not None)
        described_effects.append(effect)
        soft_confidences.append(conf)
        label_sources.append(label_source)
        evidence_texts.append(lit_text)
        vote_details.append(details)

        if (idx + 1) % 50 == 0 or (idx + 1) == len(df_eval):
            print(f"Progreso: {idx + 1}/{len(df_eval)} mutaciones analizadas.")

    df_eval["Resolved_Gene"] = resolved_genes
    df_eval["PMIDs"] = pmid_records
    df_eval["Robust_PMIDs"] = robust_pmid_records
    df_eval["GPCRdb_PMIDs"] = gpcrdb_pmid_records
    df_eval["ECO_codes"] = eco_code_records
    df_eval["evidence_level"] = evidence_levels
    df_eval["UniProt_sources"] = source_records
    df_eval["UniProt_curated_effect"] = curated_effect_records
    df_eval["is_described"] = is_described_flags
    df_eval["described_effect"] = described_effects
    df_eval["llm_confidence"] = soft_confidences
    df_eval["label_source"] = label_sources
    df_eval["evidence_sentences"] = evidence_texts
    # Diagnóstico por mutación: keywords contadas (kw_*), probabilidades NLI calibradas (nli_*)
    # y la clase que daría el NLI sin las keywords (nli_only_effect)
    details_df = pd.DataFrame(vote_details, index=df_eval.index)
    df_eval = pd.concat([df_eval, details_df], axis=1)

    print("\nNivel de evidencia:", df_eval["evidence_level"].value_counts().to_dict())
    print(f"Ground truth (evidencia curada + fenotipo claro): {int(df_eval['is_described'].sum())}")
    print("Origen de la etiqueta:", df_eval.loc[df_eval["is_described"], "label_source"].value_counts().to_dict())
    print("Clases de las descritas:", df_eval["described_effect"].value_counts().to_dict())
    if "nli_only_effect" in df_eval.columns:
        print("Clase según el NLI sin keywords:", df_eval["nli_only_effect"].value_counts().to_dict())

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
    described_counts = []
    metrics_list = []

    # Las etiquetas imputadas por k-NN salen del mismo espacio de conceptos que los clusters, así
    # que su acuerdo con los clusters es circular. La validación independiente es solo la de
    # las mutaciones descritas (etiquetas de la literatura).
    df_described = df_eval[df_eval["is_described"] == True]

    for col in cluster_cols:
        if len(df_described) > 0:
            ct_desc = pd.crosstab(
                df_described[col],
                df_described["described_effect"],
                rownames=["Cluster_ID"],
                colnames=["Described_Effect"],
                margins=True,
                margins_name="Total"
            ).reset_index()
            ct_desc.insert(0, "K_Resolution", col)
            described_counts.append(ct_desc)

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
    if described_counts:
        pd.concat(described_counts, ignore_index=True).to_csv(contingency_dir / "Contingency_described_only_counts.csv", index=False)
    if metrics_list:
        pd.DataFrame(metrics_list).to_csv(out_dir / "clustering_metrics.csv", index=False)
        print(f"Métricas y tablas consolidadas guardadas en: {out_dir}")


if __name__ == "__main__":
    main()
