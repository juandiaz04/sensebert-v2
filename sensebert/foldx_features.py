#!/usr/bin/env python3
"""
foldx_features.py
===========================================================================
Runs FoldX in-silico mutagenesis, per protein, to estimate:
  1. Monomer folding stability ddG (BuildModel)
  2. Binding interface ddG (AnalyseComplex), when a real deposited complex
     structure is found for that protein
for every mutation of that protein already present in the training dataset
-- without ever running AlphaFold/structure prediction per variant.

Structure sourcing reuses create_dataset.py's existing two-tier fetch, so
coverage matches whatever your pipeline already achieves for closeness_3d/
betweenness_3d:
  Tier 1: get_best_complex_pdb_by_uniprot() -- a real PDB complex (receptor +
          binding partner) from RCSB/PDBe, when one has been deposited.
          Gives you BOTH stability ddG and binding ddG.
  Tier 2 (fallback): AlphaFold DB monomer prediction. Gives you ONLY
          stability ddG (no partner chain to compute binding energy against).
Proteins where neither is reachable are skipped and left as NaN in the
output, same as EVE/AlphaMissense coverage elsewhere in this project.

Requires the FoldX5 binary (academic license: https://foldxsuite.crg.eu/)
reachable via --foldx-bin.

NOT part of the model training/inference pipeline -- run this once, offline,
over your full training pickle, then merge the resulting CSV into the
training DataFrame the same way utils.search_eve_scores() merges EVE scores.

Usage:
```
python foldx_features.py --dataset dataset.pkl --output foldx_scan.csv \
    --foldx-bin /opt/foldx5/foldx_20251231 --work-dir foldx_work
```
`dataset.pkl` must have columns: Protein_ID, Nomenclature (e.g. "D567N") --
i.e. the same pickle you feed into split.py / train.py.

CAVEATS (read before trusting the output):
- Column names in *.fxout files have drifted slightly between FoldX
  versions. The first run will print the columns found in Dif_*.fxout --
  inspect them once and adjust ENERGY_COLUMN_HINT below if needed.
- --analyseComplexChains grouping assumes a simple receptor-vs-single-partner
  complex (the two chains with the most residues). Heteromeric partners
  (e.g. a G-protein heterotrimer with 3 chains) need that grouping adjusted
  by hand -- check the chain list this script prints for each complex.
- Validate on the handful of literature-known mutations from your phenotype
  table before trusting this over the full dataset.
"""

import argparse
import io
import os
import re
import shutil
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, PDBIO, Select

# Reuse the structure-fetching logic already validated in create_dataset.py
# instead of duplicating it.
from sensebert.create_dataset import get_best_complex_pdb_by_uniprot, fetch_pdb_entry, fetch_alphafold_pdb, ALPHAFOLD_SOURCE

# Marker for "no structure decision given" (legacy pickles without 'structure_source');
# distinct from None/NaN, which mean "decided: no structure available".
LEGACY_SOURCE = object()


def structure_source_of(protein_df: pd.DataFrame):
    """The protein's structure decision from its rows of the training pickle
    (create_dataset.choose_structure, one value per protein), or LEGACY_SOURCE if the
    pickle predates the 'structure_source' column."""
    if "structure_source" not in protein_df.columns:
        return LEGACY_SOURCE
    sources = protein_df["structure_source"].dropna().unique()
    return sources[0] if len(sources) else None

import requests
from sensebert import http_cache

from sensebert.constants import AA1_TO_AA3, aa3_to_1


def parse_nomenclature(nom: str):
    """'D567N' -> ('D', 567, 'N'). Raises on anything that isn't a simple substitution."""
    wt_aa, pos, mut_aa = nom[0], int(nom[1:-1]), nom[-1]
    if wt_aa not in AA1_TO_AA3 or mut_aa not in AA1_TO_AA3:
        raise ValueError(f"Unrecognized amino acid letters in nomenclature: {nom}")
    return wt_aa, pos, mut_aa


def fetch_alphafold_monomer_pdb(uniprot_id: str):
    """Tier-2 fallback: exactly the AlphaFold DB model create_dataset.py uses -- the
    CANONICAL sequence's (create_dataset.fetch_alphafold_pdb), never an isoform's."""
    return fetch_alphafold_pdb(uniprot_id)


class _ChainSelector(Select):
    """BioPython PDBIO filter: keep only the given chain ID (and drop waters/hetero
    groups from it too, via the caller re-parsing what PDBIO writes if needed)."""
    def __init__(self, chain_id):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id


def strip_to_single_chain(structure, chain_id: str, out_path: Path) -> Path:
    """Writes only `chain_id` out to out_path. Used when --include-binding is off:
    BuildModel (stability ddG) never looks at the other chains anyway, so carrying
    a full multi-chain complex (e.g. an 8-chain, ~1500-residue GPCR-G-protein
    cryo-EM structure) through RepairPDB is pure wasted cost -- RepairPDB reprocesses
    the WHOLE structure it's given, not just the receptor. Precision caveat: this
    does discard real steric/packing context for mutations AT the receptor-partner
    interface specifically (their local neighborhood would include the partner chain
    in reality); for everything else it shouldn't matter, since BuildModel's repacking
    is already local to a neighborhood around the mutated residue.
    """
    io_writer = PDBIO()
    io_writer.set_structure(structure)
    io_writer.save(str(out_path), _ChainSelector(chain_id))
    return out_path


def get_reference_structure(protein_id: str, work_dir: Path, strip_to_receptor_only: bool = False,
                            structure_source=LEGACY_SOURCE):
    """Fetches the structure decided by create_dataset.choose_structure for this protein
    (the 'structure_source' column of the training pickle), so FoldX and the PTM graph
    use exactly the same structure as the closeness/betweenness/salt-bridge features:
      "complex:<PDB_ID>:<CHAIN>" -> that PDB entry; "alphafold" -> AlphaFold monomer;
      None/NaN -> no structure (returns the all-None tuple).
    Without a decision (legacy pickles without the column) it falls back to the old
    behaviour: best complex whenever one exists, AlphaFold otherwise.
    Returns (pdb_path, receptor_chain, partner_chain_or_None, is_complex, pdb_id, residue_lookup).
    If strip_to_receptor_only, pdb_path for the complex tier is reduced to just the
    receptor chain before being returned (see strip_to_single_chain) -- only makes
    sense when the caller isn't going to run AnalyseComplex against it anyway.
    """
    if structure_source is LEGACY_SOURCE:
        complex_data = get_best_complex_pdb_by_uniprot(protein_id)
    elif not isinstance(structure_source, str):
        print(f"  [{protein_id}] structure_source says no structure available -- skipping")
        return None, None, None, False, None, None
    elif structure_source.startswith("complex:"):
        _, pdb_id, chain = structure_source.split(":", 2)
        complex_data = fetch_pdb_entry(pdb_id, chain)
        if complex_data is None:
            print(f"  [{protein_id}] could not download the decided complex {pdb_id} -- skipping")
            return None, None, None, False, None, None
    elif structure_source == ALPHAFOLD_SOURCE:
        complex_data = None
    else:
        raise ValueError(f"[{protein_id}] unknown structure_source: {structure_source!r}")

    if complex_data is not None:
        full_pdb_path = work_dir / f"{protein_id}_complex.pdb"
        full_pdb_path.write_text(complex_data["pdb_string"])
        receptor_chain = complex_data["receptor_chain"]

        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(protein_id, io.StringIO(complex_data["pdb_string"]))
        chain_sizes = Counter()
        receptor_residues_by_auth_pos = {}
        for chain in structure[0]:
            for res in chain:
                if res.id[0] != " ":
                    continue
                chain_sizes[chain.id] += 1
                if chain.id == receptor_chain:
                    # res.id = (hetflag, author_residue_number, insertion_code)
                    receptor_residues_by_auth_pos[res.id[1]] = res.get_resname()
        other_chains = [c for c in chain_sizes if c != receptor_chain]
        partner_chain = max(other_chains, key=lambda c: chain_sizes[c]) if other_chains else None

        if strip_to_receptor_only:
            pdb_path = strip_to_single_chain(structure, receptor_chain, work_dir / f"{protein_id}_receptor_only.pdb")
            print(f"  [{protein_id}] Complex found: {complex_data['pdb_id']}, chains={dict(chain_sizes)}, receptor={receptor_chain} -- stripped to receptor-only ({chain_sizes[receptor_chain]} residues) for stability-only scan")
        else:
            pdb_path = full_pdb_path
            print(f"  [{protein_id}] Complex found: {complex_data['pdb_id']}, chains={dict(chain_sizes)}, receptor={receptor_chain}, partner={partner_chain}")

        return pdb_path, receptor_chain, partner_chain, True, complex_data["pdb_id"], receptor_residues_by_auth_pos

    pdb_string = fetch_alphafold_monomer_pdb(protein_id)
    if pdb_string is not None:
        pdb_path = work_dir / f"{protein_id}_monomer.pdb"
        pdb_path.write_text(pdb_string)

        # AlphaFold SHOULD model the canonical UniProt sequence 1:1 with no gaps,
        # so no SIFTS-style offset remapping is needed here -- but "should" isn't
        # "always": stale/version-mismatched entries (especially unreviewed TrEMBL
        # accessions), a different sequence than assumed at dataset-build time, or
        # a length beyond a single AlphaFold fragment can all mean a given position
        # simply isn't present. Build the same residue_lookup as the complex tier so
        # process_protein can still verify identity/existence before handing
        # anything to FoldX, instead of it crashing with "Specified residue not found".
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(protein_id, io.StringIO(pdb_string))
        residues_by_pos = {}
        for chain in structure[0]:
            for res in chain:
                if res.id[0] == " ":
                    residues_by_pos[res.id[1]] = res.get_resname()
            break  # AlphaFold monomer models have exactly one chain

        print(f"  [{protein_id}] Using AlphaFold monomer ({len(residues_by_pos)} residues, stability ddG only)")
        return pdb_path, "A", None, False, None, residues_by_pos

    print(f"  [{protein_id}] No structure found (neither complex nor AlphaFold monomer) -- skipping")
    return None, None, None, False, None, None


def fetch_uniprot_pdb_segments(pdb_id: str, uniprot_id: str, chain_id: str):
    """Queries EBI's SIFTS residue-level mapping (the same underlying resource
    get_best_complex_pdb_by_uniprot's 'best_structures' API is built on) to
    translate UniProt canonical sequence positions to THIS PDB entry's author
    residue numbering for the given chain. PDB numbering frequently does NOT
    match UniProt numbering 1:1 -- construct/cloning offsets, signal-peptide
    removal, and gaps from unresolved loops in cryo-EM/crystal structures are all
    common. Feeding FoldX a raw canonical position is what caused the observed
    "Specified residue not found" crash (std::out_of_range inside FoldX itself,
    which doesn't fail gracefully on a bad position).
    Returns a list of segments: [{"unp_start", "unp_end", "pdb_start", "pdb_end",
    "seq_start", "seq_end"}, ...] for the requested chain (pdb_* = author numbering,
    seq_* = SEQRES index), or [] if no mapping was found.
    """
    clean_uid = str(uniprot_id).split('-')[0].strip()
    url = f"https://www.ebi.ac.uk/pdbe/api/mappings/uniprot_segments/{pdb_id.lower()}"
    try:
        res = http_cache.get(url, timeout=10)
        if res.status_code != 200:
            return []
        data = res.json()
        entry = data.get(pdb_id.lower(), {})
        unp_data = entry.get("UniProt", {}).get(clean_uid, {})
        segments = []
        for mapping in unp_data.get("mappings", []):
            if str(mapping.get("chain_id", "")).strip().upper() != str(chain_id).strip().upper():
                continue
            segments.append({
                "unp_start": mapping["unp_start"],
                "unp_end": mapping["unp_end"],
                "pdb_start": mapping["start"]["author_residue_number"],
                "pdb_end": mapping["end"]["author_residue_number"],
                # SEQRES index (mmCIF label_seq_id): always present, unlike the author
                # number, which is null whenever the boundary residue is unmodeled.
                "seq_start": mapping["start"]["residue_number"],
                "seq_end": mapping["end"]["residue_number"],
            })
        return segments
    except Exception:
        return []


def fetch_seqres_to_author_map(pdb_id: str, chain_id: str):
    """SEQRES index (mmCIF label_seq_id, SIFTS 'residue_number') -> author residue
    number for every residue of the given author chain, from PDBe's residue listing
    (the legacy .pdb files fetch_pdb_entry downloads carry no _pdbx_poly_seq_scheme).
    Covers unobserved residues too; callers check presence against residue_lookup.
    Residues with an insertion code are left out: they share their author number
    with another residue, so an int position cannot address them unambiguously.
    Returns {} on any failure.
    """
    url = f"https://www.ebi.ac.uk/pdbe/api/pdb/entry/residue_listing/{pdb_id.lower()}/chain/{chain_id}"
    try:
        res = http_cache.get(url, timeout=10)
        if res.status_code != 200:
            return {}
        seq_to_auth = {}
        for molecule in res.json().get(pdb_id.lower(), {}).get("molecules", []):
            for chain in molecule.get("chains", []):
                if str(chain.get("chain_id", "")).strip().upper() != str(chain_id).strip().upper():
                    continue
                for r in chain.get("residues", []):
                    if r.get("author_residue_number") is None or (r.get("author_insertion_code") or "").strip():
                        continue
                    seq_to_auth[r["residue_number"]] = r["author_residue_number"]
        return seq_to_auth
    except Exception:
        return {}


def build_unp_to_pdb_map(segments, seqres_to_author=None):
    """unp_pos (canonical UniProt) -> pdb_author_pos.

    With `seqres_to_author` (fetch_seqres_to_author_map), the map is exact per
    residue: SIFTS segments are linear between UniProt and SEQRES numbering (SIFTS
    starts a new segment at every indel), and each SEQRES index is then translated
    to its own author number -- so gaps, renumbering jumps and unmodeled termini
    inside a segment are all handled. A segment whose UniProt and SEQRES spans
    differ in length is not linear and is skipped rather than guessed.

    Without it, falls back to a linear author-number offset within each segment.
    SIFTS reports author_residue_number as null for a boundary residue that is not
    modeled (disordered termini -- most cryo-EM/crystal structures), so this
    fallback loses every segment whose two ends are both unmodeled.
    """
    mapping = {}
    for seg in segments:
        if seqres_to_author:
            if seg["seq_end"] - seg["seq_start"] != seg["unp_end"] - seg["unp_start"]:
                continue
            seq_offset = seg["seq_start"] - seg["unp_start"]
            for unp_pos in range(seg["unp_start"], seg["unp_end"] + 1):
                auth_pos = seqres_to_author.get(unp_pos + seq_offset)
                if auth_pos is not None:
                    mapping[unp_pos] = auth_pos
            continue
        if seg["pdb_start"] is not None:
            offset = seg["pdb_start"] - seg["unp_start"]
        elif seg["pdb_end"] is not None:
            offset = seg["pdb_end"] - seg["unp_end"]
        else:
            continue
        for unp_pos in range(seg["unp_start"], seg["unp_end"] + 1):
            mapping[unp_pos] = unp_pos + offset
    return mapping


def fetch_unp_to_pdb_map(pdb_id: str, uniprot_id: str, chain_id: str):
    """Canonical UniProt position -> author residue number of `chain_id` in `pdb_id`
    (SIFTS segments + PDBe residue listing; see build_unp_to_pdb_map). {} if unmapped."""
    segments = fetch_uniprot_pdb_segments(pdb_id, uniprot_id, chain_id)
    if not segments:
        return {}
    return build_unp_to_pdb_map(segments, fetch_seqres_to_author_map(pdb_id, chain_id))


def verify_residue_identity(residue_lookup: dict, pdb_pos: int, expected_wt_aa: str) -> bool:
    """Cheap sanity check using the structure we already parsed in
    get_reference_structure: does the actual residue at pdb_pos in the receptor
    chain match the wild-type amino acid the mutation nomenclature expects? Catches
    silent mapping errors (e.g. an insertion/deletion inside a SIFTS segment) that
    would otherwise make FoldX mutate the wrong residue without any error at all.
    """
    resname = residue_lookup.get(pdb_pos)
    if resname is None:
        return False
    return aa3_to_1(resname) == expected_wt_aa


def _run_foldx(cmd, cwd: Path, log_name: str):
    """Runs a FoldX command with its combined stdout+stderr captured to cwd/log_name
    instead of inheriting the parent terminal. Critical once several FoldX processes
    run concurrently (run_build_model_parallel) -- without this, a crash in one of
    them is unreadable, interleaved with the other workers' output on a shared
    terminal. On failure (nonzero exit, including a negative returncode from being
    killed by a signal like SIGABRT/SIGSEGV) raises with the log's tail attached.
    """
    log_path = cwd / log_name
    with open(log_path, "w") as log_f:
        result = subprocess.run(cmd, cwd=cwd, stdout=log_f, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        signal_note = f" (killed by signal {-result.returncode})" if result.returncode < 0 else ""
        try:
            tail = "".join(log_path.read_text(errors="replace").splitlines(keepends=True)[-40:])
        except Exception:
            tail = "(could not read log file)"
        raise RuntimeError(
            f"FoldX exited with code {result.returncode}{signal_note}: {' '.join(cmd)}\n"
            f"Full log: {log_path}\nLast lines:\n{tail}"
        )
    return log_path


def repair_structure(foldx_bin: str, pdb_path: Path, work_dir: Path) -> Path:
    cmd = [foldx_bin, "--command=RepairPDB", f"--pdb={pdb_path.name}"]
    _run_foldx(cmd, work_dir, "foldx_repair.log")
    repaired = work_dir / f"{pdb_path.stem}_Repair.pdb"
    if not repaired.exists():
        raise FileNotFoundError(f"RepairPDB did not produce {repaired}; check {work_dir / 'foldx_repair.log'}")
    return repaired


def write_mutant_list(mutations, chain_id: str, out_path: Path):
    with open(out_path, "w") as f:
        for wt_aa, pos, mut_aa in mutations:
            f.write(f"{wt_aa}{chain_id}{pos}{mut_aa};\n")


def parse_fxout(fxout_path: Path) -> pd.DataFrame:
    with open(fxout_path) as f:
        lines = f.readlines()
    header_idx = next(i for i, l in enumerate(lines) if l.startswith("Pdb"))
    return pd.read_csv(fxout_path, sep="\t", skiprows=header_idx)


# FoldX BuildModel names every mutant model <pdb>_<mutation index>_<run>.pdb (<pdb>_<mutation
# index>.pdb in some versions with a single run); the mutation index is the 1-based line of
# individual_list.txt.
_MODEL_NAME = re.compile(r"_(\d+)(?:_(\d+))?\.pdb$")


def model_index(name):
    """(mutation index, run) of a BuildModel mutant model name, or None if it is not one."""
    m = _MODEL_NAME.search(str(name))
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2)) if m.group(2) is not None else 0


def aggregate_runs(dif_df: pd.DataFrame, n_mutations: int, num_runs: int, source) -> pd.DataFrame:
    """Dif_*.fxout has ONE ROW PER MUTATION AND RUN (numberOfRuns > 1 -> several rows per
    mutation). Returns exactly one row per mutation, in individual_list order: the mean over
    runs of every energy term, plus 'total energy SD' (spread over runs, a reliability
    measure). Rows are matched to mutations by the model name, never by position, and any
    count mismatch raises instead of silently misaligning energies with mutations."""
    idx = [model_index(n) for n in dif_df["Pdb"]]
    if any(i is None for i in idx):
        raise RuntimeError(f"Unexpected model names in {source}: {dif_df['Pdb'].head().tolist()}")
    dif_df = dif_df.assign(_mutation=[i[0] for i in idx], _run=[i[1] for i in idx])
    found = sorted(dif_df["_mutation"].unique())
    if found != list(range(1, n_mutations + 1)) or len(dif_df) != n_mutations * num_runs:
        raise RuntimeError(
            f"{source}: {len(dif_df)} rows for mutation indices {found[:5]}...{found[-3:]}, expected "
            f"{n_mutations} mutations x {num_runs} runs -- refusing to guess the alignment"
        )
    energy_cols = [c for c in dif_df.columns if c not in ("Pdb", "_mutation", "_run")
                   and pd.api.types.is_numeric_dtype(dif_df[c])]
    grouped = dif_df.groupby("_mutation")
    out = grouped[energy_cols].mean().sort_index()
    if "total energy" in energy_cols:
        out["total energy SD"] = grouped["total energy"].std(ddof=0).sort_index()
    out.insert(0, "Pdb", [f"model_{i}" for i in out.index])
    return out.reset_index(drop=True)


def run_build_model(foldx_bin: str, repaired_pdb: Path, mutant_list_path: Path, work_dir: Path, num_runs: int) -> pd.DataFrame:
    local_list = work_dir / "individual_list.txt"
    shutil.copy(mutant_list_path, local_list)
    n_mutations = sum(1 for line in local_list.read_text().splitlines() if line.strip())
    cmd = [
        foldx_bin, "--command=BuildModel", f"--pdb={repaired_pdb.name}",
        f"--mutant-file={local_list.name}", f"--numberOfRuns={num_runs}",
    ]
    _run_foldx(cmd, work_dir, "foldx_buildmodel.log")
    dif_file = work_dir / f"Dif_{repaired_pdb.stem}.fxout"
    if not dif_file.exists():
        raise FileNotFoundError(f"BuildModel did not produce {dif_file}; check {work_dir / 'foldx_buildmodel.log'}")
    return aggregate_runs(parse_fxout(dif_file), n_mutations, num_runs, dif_file)


def _run_build_model_chunk(args):
    """Worker for run_build_model_parallel: runs BuildModel on one mutation chunk
    inside its own isolated subdirectory (own copy of the repaired PDB), so
    concurrent FoldX processes never fight over the same fixed output filenames
    (Dif_<pdb>.fxout, WT_<pdb>_*.pdb, etc.)."""
    foldx_bin, repaired_pdb, chunk_mutations, chain_id, num_runs, chunk_dir = args
    chunk_dir.mkdir(parents=True, exist_ok=True)
    local_pdb = chunk_dir / repaired_pdb.name
    shutil.copy(repaired_pdb, local_pdb)

    mutant_list_path = chunk_dir / "individual_list_input.txt"
    write_mutant_list(chunk_mutations, chain_id, mutant_list_path)

    df = run_build_model(foldx_bin, local_pdb, mutant_list_path, chunk_dir, num_runs)
    # Mutant models land in chunk_dir too (e.g. <pdb>_1.pdb, <pdb>_2.pdb, ...),
    # so downstream AnalyseComplex can find them via chunk_dir.glob(...).
    return chunk_dir, df


def run_build_model_parallel(foldx_bin: str, repaired_pdb: Path, mutations, chain_id: str, work_dir: Path, num_runs: int, n_workers: int):
    """Splits `mutations` into n_workers contiguous chunks and runs BuildModel for
    each chunk in its own subdirectory concurrently. FoldX itself is single-process
    per invocation, so this is the actual lever for speed once you're down to a
    single protein: RepairPDB already only runs once, BuildModel is what's slow.
    Returns (combined_df, list_of_chunk_dirs) -- chunk_dirs preserved so the caller
    can still find each chunk's mutant PDBs for AnalyseComplex afterwards.
    """
    n_workers = max(1, min(n_workers, len(mutations)))
    chunk_size = -(-len(mutations) // n_workers)  # ceil division
    chunks = [mutations[i:i + chunk_size] for i in range(0, len(mutations), chunk_size)]

    tasks = [
        (foldx_bin, repaired_pdb, chunk, chain_id, num_runs, work_dir / f"chunk_{i}")
        for i, chunk in enumerate(chunks)
    ]

    results = [None] * len(tasks)
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        future_to_idx = {executor.submit(_run_build_model_chunk, task): i for i, task in enumerate(tasks)}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = future.result()  # raises here if a chunk's FoldX call failed

    chunk_dirs = [r[0] for r in results]
    combined_df = pd.concat([r[1] for r in results], ignore_index=True)
    return combined_df, chunk_dirs


def run_analyse_complex(foldx_bin: str, pdb_path: Path, receptor_chain: str, partner_chain: str, work_dir: Path):
    cmd = [
        foldx_bin, "--command=AnalyseComplex", f"--pdb={pdb_path.name}",
        f"--analyseComplexChains={receptor_chain},{partner_chain}",
    ]
    try:
        _run_foldx(cmd, work_dir, f"foldx_analysecomplex_{pdb_path.stem}.log")
    except RuntimeError as e:
        print(f"    AnalyseComplex failed on {pdb_path.name}: {e}")
        return None
    interaction_file = work_dir / f"Interaction_{pdb_path.stem}_AC.fxout"
    if not interaction_file.exists():
        return None
    df = parse_fxout(interaction_file)
    energy_col = next((c for c in df.columns if "Interaction Energy" in c), None)
    if energy_col is None:
        print(f"    WARNING: no 'Interaction Energy' column in {interaction_file}. Columns: {df.columns.tolist()}")
        return None
    return float(df[energy_col].iloc[0])


def _analyse_complex_task(args):
    foldx_bin, pdb_path, receptor_chain, partner_chain, cwd = args
    return run_analyse_complex(foldx_bin, pdb_path, receptor_chain, partner_chain, cwd)


def process_protein(protein_id: str, mutations_df: pd.DataFrame, foldx_bin: str, base_work_dir: Path,
                     num_runs: int, n_workers: int, include_binding: bool = False, keep_pdbs: bool = False) -> pd.DataFrame:
    work_dir = base_work_dir / protein_id
    # Always start from a clean directory. A protein that crashed on a previous
    # attempt (e.g. before the SIFTS/identity-verification fixes) returns early
    # via the except block below WITHOUT reaching the end-of-function cleanup, so
    # its chunk_N/Dif_*.fxout from that failed run can be left sitting on disk.
    # On a resumed run with the same --work-dir, mkdir(exist_ok=True) would reuse
    # that dirty directory, and if FoldX appends to an existing Dif_*.fxout rather
    # than overwriting it, leftover rows from the earlier failed attempt(s) get
    # silently added to this run's results -- misaligning energies against the
    # wrong mutations rather than just producing a detectable row-count mismatch.
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    pdb_path, receptor_chain, partner_chain, is_complex, pdb_id, residue_lookup = get_reference_structure(
        protein_id, work_dir, strip_to_receptor_only=not include_binding,
        structure_source=structure_source_of(mutations_df),
    )
    if pdb_path is None:
        return pd.DataFrame()

    pos_map = {}
    if is_complex:
        pos_map = fetch_unp_to_pdb_map(pdb_id, protein_id, receptor_chain)
        if not pos_map:
            print(f"  [{protein_id}] WARNING: no SIFTS UniProt<->PDB mapping found for {pdb_id} chain {receptor_chain} -- cannot safely translate canonical positions to this structure's numbering, skipping protein.")
            return pd.DataFrame()

    mutations, valid_rows = [], []
    skipped_unmapped, skipped_mismatch = [], []
    for _, row in mutations_df.iterrows():
        try:
            wt_aa, pos, mut_aa = parse_nomenclature(row["Nomenclature"])
        except ValueError:
            continue

        if is_complex:
            # Canonical UniProt numbering (from Nomenclature) does not generally match
            # this PDB entry's own author residue numbering -- translate via SIFTS.
            mapped_pos = pos_map.get(pos)
            if mapped_pos is None:
                skipped_unmapped.append(row["Nomenclature"])
                continue
            pos = mapped_pos

        # Verify the (possibly remapped) residue actually exists in the structure we
        # parsed AND matches the expected WT amino acid, regardless of tier. AlphaFold
        # models SHOULD number 1:1 with the UniProt canonical sequence, but stale/
        # version-mismatched entries (common for unreviewed TrEMBL accessions), a
        # different reference sequence than assumed when the dataset was built, or a
        # protein split across multiple AlphaFold fragments can all break that
        # assumption silently. This is what was causing FoldX to crash entirely
        # ("Specified residue not found" -> uncaught C++ exception) instead of just
        # skipping the one bad mutation.
        if not verify_residue_identity(residue_lookup, pos, wt_aa):
            skipped_mismatch.append(row["Nomenclature"])
            continue

        mutations.append((wt_aa, pos, mut_aa))
        valid_rows.append(row["Nomenclature"])  # keep the ORIGINAL canonical nomenclature for merging back later

    if skipped_unmapped:
        print(f"  [{protein_id}] Skipped {len(skipped_unmapped)} mutation(s) not resolved in {pdb_id} (outside modeled range): {skipped_unmapped[:8]}{'...' if len(skipped_unmapped) > 8 else ''}")
    if skipped_mismatch:
        print(f"  [{protein_id}] Skipped {len(skipped_mismatch)} mutation(s) where the residue at the expected position doesn't exist or doesn't match the WT amino acid in this structure: {skipped_mismatch[:8]}{'...' if len(skipped_mismatch) > 8 else ''}")
    if not mutations:
        return pd.DataFrame()

    try:
        repaired_pdb = repair_structure(foldx_bin, pdb_path, work_dir)
        # BuildModel is the expensive step (rotamer repacking per mutation); split
        # the mutation list across n_workers parallel FoldX processes, each in its
        # own subdirectory so their fixed-name output files don't collide.
        stability_df, chunk_dirs = run_build_model_parallel(
            foldx_bin, repaired_pdb, mutations, receptor_chain, work_dir, num_runs, n_workers
        )
    except (subprocess.CalledProcessError, FileNotFoundError, RuntimeError) as e:
        print(f"  [{protein_id}] FoldX BuildModel failed: {e}")
        return pd.DataFrame()

    # aggregate_runs already guarantees one row per mutation per chunk; this is the last
    # line of defence -- a mismatch means the alignment cannot be trusted, so nothing of
    # this protein is written rather than energies attached to the wrong mutations
    if len(stability_df) != len(valid_rows):
        print(f"  [{protein_id}] ERROR: {len(stability_df)} FoldX rows vs {len(valid_rows)} mutations -- skipping protein.")
        return pd.DataFrame()
    n = len(valid_rows)
    stability_df = stability_df.copy()
    stability_df["Protein_ID"] = protein_id
    stability_df["Nomenclature"] = valid_rows

    if include_binding and is_complex and partner_chain is not None:
        wt_energy = run_analyse_complex(foldx_bin, repaired_pdb, receptor_chain, partner_chain, work_dir)

        # Mutant models live inside each chunk's own subdirectory, one per mutation AND
        # run (<pdb>_<mutation>_<run>.pdb). Each model is assigned to its mutation by the
        # index in its NAME (a plain sorted() put _10 before _2), and the runs of a
        # mutation are averaged -- the same treatment as the stability energies.
        mutant_pdb_tasks, task_keys = [], []
        for chunk_pos, chunk_dir in enumerate(chunk_dirs):
            local_repaired = chunk_dir / repaired_pdb.name
            for mutant_pdb in chunk_dir.glob(f"{local_repaired.stem}_*.pdb"):
                key = model_index(mutant_pdb.name)
                if key is None:
                    continue
                mutant_pdb_tasks.append((foldx_bin, mutant_pdb, receptor_chain, partner_chain, chunk_dir))
                task_keys.append((chunk_pos, key[0]))  # (chunk, mutation index within chunk)

        per_mutation = {}
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            future_to_idx = {executor.submit(_analyse_complex_task, t): i for i, t in enumerate(mutant_pdb_tasks)}
            for future in as_completed(future_to_idx):
                mut_energy = future.result()
                if mut_energy is not None and wt_energy is not None:
                    per_mutation.setdefault(task_keys[future_to_idx[future]], []).append(mut_energy - wt_energy)

        # Chunk order, then mutation index: the same order as stability_df / valid_rows
        ordered = sorted({k for k in task_keys})
        if len(ordered) == n:
            stability_df["ddG_binding"] = [float(np.mean(per_mutation[k])) if k in per_mutation else None for k in ordered]
        else:
            print(f"  [{protein_id}] WARNING: models for {len(ordered)} mutations vs {n} requested -- "
                  "not trusting ddG_binding alignment, leaving NaN.")
            stability_df["ddG_binding"] = None
    else:
        stability_df["ddG_binding"] = None

    if not keep_pdbs:
        # We've already parsed everything we need (Dif_*.fxout / Interaction_*.fxout)
        # into stability_df -- the structure files themselves (WT/mutant PDBs, repair
        # copies scattered across chunk_dirs) are pure scratch space at this point.
        shutil.rmtree(work_dir, ignore_errors=True)

    return stability_df


def merge_into_training_pickle(df: pd.DataFrame, foldx_df: pd.DataFrame, output_path: str, downcast_float32: bool = True) -> pd.DataFrame:
    """Left-merges the FoldX energy columns onto the full training DataFrame by
    (Protein_ID, Nomenclature) and saves the result -- same pattern as
    utils.search_eve_scores()/search_alpha_missense_scores(): rows FoldX didn't
    cover (no structure found, parse failure, etc.) simply get NaN, they are not
    dropped from the dataset.

    A left join keeps EVERY row of `df` (not just the ones FoldX actually scored),
    so each new column is a dense float64 array sized to the FULL dataset even
    though almost all of it is NaN -- e.g. ~25 FoldX energy columns x 500k rows x
    8 bytes/float64 is ~100MB, regardless of how few rows have real values.
    downcast_float32 halves that. For a bigger win, name `output_path` with a
    .gz/.bz2/.xz/.zip suffix -- to_pickle/read_pickle infer compression from the
    extension automatically (no changes needed anywhere else that reads this
    pickle), and NaN-heavy data compresses extremely well.
    """
    foldx_df = foldx_df.copy()
    rename_map = {
        c: "foldx_" + c.strip().lower().replace(" ", "_")
        for c in foldx_df.columns
        if c not in ("Protein_ID", "Nomenclature")
    }
    foldx_df = foldx_df.rename(columns=rename_map)

    if downcast_float32:
        float_cols = foldx_df.select_dtypes(include=["float64"]).columns
        foldx_df[float_cols] = foldx_df[float_cols].astype("float32")

    merged = df.merge(foldx_df, on=["Protein_ID", "Nomenclature"], how="left")
    merged.to_pickle(output_path)

    coverage_col = next(iter(rename_map.values()), None)
    n_matched = merged[coverage_col].notna().sum() if coverage_col else 0
    print(f"\nMerged into training pickle: {n_matched} / {len(df)} rows now have FoldX features.")
    print(f"New columns ({'float32' if downcast_float32 else 'float64'}): {list(rename_map.values())}")
    print(f"Saved: {output_path}" + (" (compressed)" if str(output_path).endswith((".gz", ".bz2", ".xz", ".zip")) else " (uncompressed -- name it .pkl.gz to shrink it a lot, NaN-heavy data compresses very well)"))
    return merged


def main():
    parser = argparse.ArgumentParser(description="FoldX-based per-protein ddG stability/binding scan over a full training dataset")
    parser.add_argument("--dataset", required=True, help="Training PKL with columns Protein_ID, Nomenclature")
    parser.add_argument("--output", required=True, help="Output CSV path for the raw FoldX scan results -- written incrementally, one protein at a time, and used to RESUME: proteins already present here are skipped on a re-run")
    parser.add_argument("--merged-output", default=None, help="If set, also left-merge the FoldX columns onto --dataset (by Protein_ID+Nomenclature) and save the updated training pickle here, once scanning finishes")
    parser.add_argument("--foldx-bin", required=True, help="Path to the FoldX5 executable")
    parser.add_argument("--work-dir", default="foldx_work", help="Scratch directory (one subfolder per protein)")
    parser.add_argument("--num-runs", type=int, default=3, help="FoldX numberOfRuns for BuildModel averaging")
    parser.add_argument("--proteins", nargs="*", default=None, help="Restrict to these Protein_IDs (default: all in the dataset)")
    parser.add_argument("--protein-workers", type=int, default=1, help="Number of PROTEINS to process concurrently (default: 1, sequential). This is the main speed lever at large scale -- most of the per-protein cost (structure fetch, RepairPDB) is fixed overhead independent of mutation count, so it doesn't parallelize away by splitting one protein's mutation list. Total concurrent FoldX processes is roughly protein-workers * parallel-workers -- keep that product within your CPU/RAM budget.")
    parser.add_argument("--parallel-workers", type=int, default=1, help="FoldX processes to run concurrently PER PROTEIN, splitting its mutation list into this many chunks (default: 1). Only worth raising for proteins with a lot of mutations; at large protein counts, prefer raising --protein-workers instead.")
    parser.add_argument("--include-binding", action="store_true", help="Also run AnalyseComplex for binding ddG when a complex structure is found (default: stability ddG only, via BuildModel)")
    parser.add_argument("--keep-pdbs", action="store_true", help="Keep the structure files FoldX generates (WT/repaired/mutant PDBs) instead of deleting them once their energies are parsed (default: delete, keep only the numeric output)")
    parser.add_argument("--keep-float64", action="store_true", help="Don't downcast the new foldx_* columns to float32 when writing --merged-output (default: downcast, halves its size on disk)")
    args = parser.parse_args()
    n_workers = args.parallel_workers

    df = pd.read_pickle(args.dataset) if args.dataset.endswith((".pkl", ".pkl.gz")) else pd.read_csv(args.dataset)
    protein_ids = args.proteins if args.proteins else sorted(df["Protein_ID"].unique())

    output_path = Path(args.output)
    already_done = set()
    if output_path.exists():
        try:
            already_done = set(pd.read_csv(output_path, usecols=["Protein_ID"])["Protein_ID"].unique())
            print(f"Resuming: {output_path} already has results for {len(already_done)} protein(s) -- skipping those.")
        except Exception as e:
            print(f"Could not read existing {output_path} to resume ({e}) -- starting fresh (it will be overwritten).")
            output_path.unlink(missing_ok=True)

    protein_ids = [p for p in protein_ids if p not in already_done]
    print(f"Dataset has {len(df)} mutations total across all proteins; {len(protein_ids)} protein(s) left to scan.")
    print(f"{args.protein_workers} concurrent protein(s) x {n_workers} FoldX worker(s) per protein.")
    print(f"Binding ddG: {'ON' if args.include_binding else 'OFF (stability only)'} | Keep PDBs: {'ON' if args.keep_pdbs else 'OFF (cleaned up per protein)'}")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    write_lock = threading.Lock()
    header_written = output_path.exists() and len(already_done) > 0
    n_done = 0
    n_scored_total = 0

    # FoldX doesn't always compute/print every energy term for every structure
    # (e.g. disulfide, water bridge, electrostatic kon are conditional on what's
    # actually present) -- so different proteins' Dif_*.fxout can have different
    # column sets. Blindly appending via to_csv(mode='a', header=False) assumes a
    # FIXED schema; if a later protein's columns differ from whatever protein
    # first fixed the CSV header, its values silently land under the WRONG column
    # names instead of producing a clean NaN. Fix the schema once (from the
    # existing file on resume, or from the first result otherwise) and reindex
    # every subsequent result to it before writing.
    canonical_columns = None
    if output_path.exists() and header_written:
        canonical_columns = pd.read_csv(output_path, nrows=0).columns.tolist()

    def save_result(protein_id, result):
        nonlocal header_written, n_scored_total, canonical_columns
        if result.empty:
            return
        with write_lock:
            if canonical_columns is None:
                canonical_columns = result.columns.tolist()
            else:
                extra = [c for c in result.columns if c not in canonical_columns]
                if extra:
                    print(f"  [{protein_id}] WARNING: FoldX produced {len(extra)} column(s) not seen before ({extra}) -- dropping them to keep the CSV schema consistent.")
                result = result.reindex(columns=canonical_columns)
            result.to_csv(output_path, mode="a", header=not header_written, index=False)
            header_written = True
        n_scored_total += len(result)

    protein_groups = {pid: g for pid, g in df.groupby("Protein_ID") if pid in set(protein_ids)}

    with ThreadPoolExecutor(max_workers=args.protein_workers) as executor:
        future_to_pid = {
            executor.submit(
                process_protein, pid, protein_groups[pid], args.foldx_bin, work_dir, args.num_runs, n_workers,
                include_binding=args.include_binding, keep_pdbs=args.keep_pdbs,
            ): pid
            for pid in protein_ids
        }
        for future in as_completed(future_to_pid):
            protein_id = future_to_pid[future]
            n_done += 1
            try:
                result = future.result()
                save_result(protein_id, result)
                print(f"[{n_done}/{len(protein_ids)}] {protein_id} done -- {len(result)} mutations scored (running total: {n_scored_total})")
            except Exception as e:
                print(f"[{n_done}/{len(protein_ids)}] {protein_id} FAILED: {e}")

    if n_scored_total == 0 and not already_done:
        print("No results produced -- check FoldX logs under --work-dir.")
        sys.exit(1)

    print(f"\nScan complete. Results saved incrementally to: {output_path}")

    if args.merged_output:
        final_df = pd.read_csv(output_path)
        n_binding = final_df["ddG_binding"].notna().sum() if "ddG_binding" in final_df.columns else 0
        print(f"Mutations with stability ddG: {len(final_df)} / {len(df)}")
        print(f"Mutations with binding ddG:   {n_binding} / {len(df)}")
        merge_into_training_pickle(df, final_df, args.merged_output, downcast_float32=not args.keep_float64)


if __name__ == "__main__":
    main()
