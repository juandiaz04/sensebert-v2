#!/usr/bin/env python3
"""
ontology_keyword_expansion.py
===========================================================================
Semi-automated candidate-keyword generation for valid_cluster.py's
TAXONOMY_KEYWORDS, sourced from Gene Ontology (GO, via QuickGO) and the
Human Phenotype Ontology (HP, via EBI's OLS4), instead of hand-picked terms.

GO and HP are two SEPARATE, disconnected ontologies -- there is no direct
graph link between a GO term (molecular mechanism, e.g. "constitutive GPCR
activation") and an HP term (clinical phenotype, e.g. "primary amenorrhea").
Each seed below carries an explicit `source` ("go" or "hp") that YOU assign;
the script never tries to infer or bridge between ontologies automatically.
Combining the two only happens at the output table level: several seeds
(some GO, some HP) can share the same `class`, so a class's final keyword
list mixes mechanism-level and phenotype-level terms, even though each
individual expansion stayed within its own ontology's hierarchy.

Two expansion modes, per seed:
  "down"    -- all TRUE descendants via is_a/part_of (good when the seed is
               a broad/umbrella term with real subtypes below it).
  "sibling" -- go up to the seed's own parent(s), then take every sibling
               under that parent (good when the seed is already fairly
               specific -- e.g. GO:0007189 "adenylate cyclase-ACTIVATING
               GPCR signaling" has almost no children of its own, but its
               parent GO:0007188 also has GO:0007193 "adenylate cyclase-
               INHIBITING GPCR signaling" as a sibling, which is exactly
               the kind of activating/inhibiting contrast this taxonomy
               needs and "down" expansion would never surface).
Both modes end the same way: fetch every resulting term's label + synonyms,
one row per (term, synonym) pair, with empty `accepted`/`rationale` columns
for manual review -- the disclosed audit trail is what makes the keyword
list citable rather than an opaque "we picked these" list.

IMPORTANT -- read before trusting this over many seeds:
- The GO/QuickGO path (https://www.ebi.ac.uk/QuickGO/services/...) has been
  verified against live queries this session.
- The HP/OLS4 synonym fetch goes through /api/search (verified live: it
  returned Premature ovarian insufficiency's 7 exact_synonyms correctly)
  rather than the direct /api/ontologies/hp/terms/{iri} endpoint, which an
  earlier version of this script used and which silently returned NO
  synonyms for every HP term (the field name/shape on that specific
  endpoint was never actually confirmed live -- this version avoids it).
  HP descendants still use hierarchicalDescendants, which DID return
  correct results in your run (e.g. HP:0000789 Infertility -> Male/Female
  infertility) -- only the per-term synonym fetch was broken, not descendants.

Usage:
python ontology_keyword_expansion.py --output candidate_terms.csv

Edit the SEEDS list below to add/remove seed terms per taxonomy class.
"""

import argparse
import csv
import time
import urllib.parse

import requests

# Edit this list: one entry per seed term you want to expand.
# "class"  -- must match a key in valid_cluster.py's TAXONOMY_KEYWORDS.
# "source" -- "go" or "hp"; tells the script which ontology API to use.
# "mode"   -- "down" (descendants) or "sibling" (parent's other children).
SEEDS = [
    {"class": "promiscous_activation", "source": "go", "id": "GO:0038034", "mode": "down"},     # signal transduction in absence of ligand
    {"class": "promiscous_activation", "source": "go", "id": "GO:0038035", "mode": "sibling"},   # ligand-independent adenylate cyclase-activating GPCR signaling (leaf -> use its siblings instead)
    {"class": "promiscous_activation", "source": "go", "id": "GO:0007189", "mode": "sibling"},   # adenylate cyclase-activating GPCR signaling -> sibling GO:0007193 is the inhibiting contrast
    {"class": "signaling_failure",     "source": "go", "id": "GO:0106072", "mode": "down"},      # negative regulation of adenylate cyclase-activating GPCR signaling
    {"class": "signaling_failure",     "source": "hp", "id": "HP:0000786", "mode": "down"},      # Primary amenorrhea
    {"class": "signaling_failure",     "source": "hp", "id": "HP:0008209", "mode": "down"},      # Premature ovarian insufficiency
    {"class": "signaling_failure",     "source": "hp", "id": "HP:0000815", "mode": "down"},      # Hypergonadotropic hypogonadism
    {"class": "signaling_failure",     "source": "hp", "id": "HP:0000789", "mode": "down"},      # Infertility
]

GO_TERM_URL = "https://www.ebi.ac.uk/QuickGO/services/ontology/go/terms/{id}"
GO_DESCENDANTS_URL = "https://www.ebi.ac.uk/QuickGO/services/ontology/go/terms/{id}/descendants?relations=is_a,part_of"
GO_PARENTS_URL = "https://www.ebi.ac.uk/QuickGO/services/ontology/go/terms/{id}/ancestors?relations=is_a,part_of"
GO_CHILDREN_URL = "https://www.ebi.ac.uk/QuickGO/services/ontology/go/terms/{id}/children"

OLS4_SEARCH_URL = "https://www.ebi.ac.uk/ols4/api/search"
OLS4_BASE = "https://www.ebi.ac.uk/ols4/api/ontologies/hp/terms/{iri}"
OLS4_DESCENDANTS = OLS4_BASE + "/hierarchicalDescendants?size=100"


def _double_encode_iri(term_id: str) -> str:
    """OLS4 expects the term IRI, double URL-encoded, in the path.
    'HP:0008209' -> 'http://purl.obolibrary.org/obo/HP_0008209' -> encoded twice.
    """
    iri = f"http://purl.obolibrary.org/obo/{term_id.replace(':', '_')}"
    return urllib.parse.quote(urllib.parse.quote(iri, safe=""), safe="")


# --------------------------------------------------------------------------
# GO (QuickGO)
# --------------------------------------------------------------------------
def fetch_go_descendants(go_id: str):
    r = requests.get(GO_DESCENDANTS_URL.format(id=go_id), timeout=20)
    r.raise_for_status()
    results = r.json().get("results", [])
    if not results:
        return []
    return [d for d in results[0].get("descendants", []) if d != go_id]


def fetch_go_siblings(go_id: str):
    """Immediate parent(s) via is_a/part_of, then every OTHER child of those
    parents (excluding go_id itself). Good for terms that are already fairly
    specific and have few/no children of their own.
    """
    r = requests.get(GO_PARENTS_URL.format(id=go_id), timeout=20)
    r.raise_for_status()
    results = r.json().get("results", [])
    if not results:
        return []
    ancestors = results[0].get("ancestors", [])
    # ancestors includes the term's whole lineage up to the ontology root; the
    # DIRECT parent(s) are the ones whose own children list includes go_id --
    # cheapest correct way to find that is just to check each ancestor's children.
    siblings = set()
    for anc_id in ancestors:
        if anc_id == go_id:
            continue
        try:
            r2 = requests.get(GO_CHILDREN_URL.format(id=anc_id), timeout=20)
            r2.raise_for_status()
            children = r2.json().get("results", [{}])[0].get("children", [])
        except Exception:
            continue
        child_ids = [c["id"] for c in children]
        if go_id in child_ids:
            siblings.update(c["id"] for c in children if c["id"] != go_id)
    return sorted(siblings)


def fetch_go_term(go_id: str):
    r = requests.get(GO_TERM_URL.format(id=go_id), timeout=20)
    r.raise_for_status()
    results = r.json().get("results", [])
    if not results:
        return None, []
    term = results[0]
    label = term.get("name", "")
    syns = [(s.get("name", ""), s.get("type", "")) for s in term.get("synonyms", [])]
    return label, syns


# --------------------------------------------------------------------------
# HP (OLS4)
# --------------------------------------------------------------------------
def fetch_hp_descendants(hp_id: str):
    iri = _double_encode_iri(hp_id)
    r = requests.get(OLS4_DESCENDANTS.format(iri=iri), timeout=20)
    r.raise_for_status()
    terms = r.json().get("_embedded", {}).get("terms", [])
    return [t.get("obo_id") for t in terms if t.get("obo_id")]


def fetch_hp_term(hp_id: str, label_hint: str = None):
    """Uses /api/search (verified live to return exact_synonyms/related_synonyms
    correctly), NOT the direct /terms/{iri} endpoint -- that one returned every
    HP term with zero synonyms in testing; its actual field name/shape for
    synonyms on THIS specific endpoint was never confirmed.
    Searches by obo_id (OLS4 indexes it) and picks the doc whose obo_id matches
    exactly, to avoid accidentally grabbing an unrelated top hit.
    """
    r = requests.get(OLS4_SEARCH_URL, params={"q": hp_id, "ontology": "hp"}, timeout=20)
    r.raise_for_status()
    docs = r.json().get("response", {}).get("docs", [])
    match = next((d for d in docs if d.get("obo_id") == hp_id), None)
    if match is None and docs:
        match = docs[0]  # fallback: best-scored hit, but log a warning below
    if match is None:
        return label_hint, []
    label = match.get("label", label_hint)
    syns = [(s, "exact") for s in match.get("exact_synonyms", []) or []]
    syns += [(s, "related") for s in match.get("related_synonyms", []) or []]
    return label, syns


# --------------------------------------------------------------------------
def expand_seed(seed, delay=0.3):
    seed_id, source, cls, mode = seed["id"], seed["source"], seed["class"], seed.get("mode", "down")
    rows = []

    if source == "go":
        seed_label, seed_syns = fetch_go_term(seed_id)
        related_ids = fetch_go_descendants(seed_id) if mode == "down" else fetch_go_siblings(seed_id)
    elif source == "hp":
        seed_label, seed_syns = fetch_hp_term(seed_id)
        related_ids = fetch_hp_descendants(seed_id) if mode == "down" else []
        if mode == "sibling" and source == "hp":
            print(f"  WARNING: 'sibling' mode not implemented for HP seeds yet ({seed_id}) -- falling back to seed only")
    else:
        raise ValueError(f"Unknown source '{source}' for seed {seed_id} (expected 'go' or 'hp')")

    all_term_ids = [seed_id] + [i for i in related_ids if i != seed_id]
    print(f"  {seed_id} ({seed_label!r}, mode={mode}) -> {len(all_term_ids) - 1} related term(s)")

    for term_id in all_term_ids:
        if term_id == seed_id:
            label, syns = seed_label, seed_syns
        else:
            time.sleep(delay)
            label, syns = (fetch_go_term(term_id) if source == "go" else fetch_hp_term(term_id))

        rows.append({
            "class": cls, "seed_id": seed_id, "seed_label": seed_label, "mode": mode,
            "term_id": term_id, "term_label": label,
            "synonym_type": "label", "synonym_text": label,
            "accepted": "", "rationale": "",
        })
        for syn_text, syn_type in syns:
            rows.append({
                "class": cls, "seed_id": seed_id, "seed_label": seed_label, "mode": mode,
                "term_id": term_id, "term_label": label,
                "synonym_type": syn_type, "synonym_text": syn_text,
                "accepted": "", "rationale": "",
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Expand ontology seed terms into a candidate keyword table")
    parser.add_argument("--output", default="candidate_terms.csv")
    parser.add_argument("--delay", type=float, default=0.3, help="Seconds between requests (politeness)")
    args = parser.parse_args()

    all_rows = []
    for seed in SEEDS:
        print(f"Expanding seed: {seed['id']} (class={seed['class']}, source={seed['source']}, mode={seed.get('mode', 'down')})")
        try:
            all_rows.extend(expand_seed(seed, delay=args.delay))
        except Exception as e:
            print(f"  FAILED: {e}")
        time.sleep(args.delay)

    if not all_rows:
        print("No rows produced -- check the errors above.")
        return

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "seed_id", "seed_label", "mode", "term_id", "term_label", "synonym_type", "synonym_text", "accepted", "rationale"])
        writer.writeheader()
        writer.writerows(all_rows)

    unique_terms = {(r["class"], r["term_id"]): r["term_label"] for r in all_rows}
    print(f"\n{len(all_rows)} candidate rows ({len(unique_terms)} unique terms) written to {args.output}")
    print("Open it, fill in 'accepted' (Y/N) and 'rationale' for excluded terms -- that becomes your supplementary table.")


if __name__ == "__main__":
    main()