"""Resistance annotation, and the check that it landed on the right nodes.

AMRFinderPlus is run on the *dereplicated* protein set whose FASTA headers are
the CDS node ids, so its ``Protein id`` column comes back as a node id and the
join is an identity. This module runs it and then verifies that identity rather
than assuming it: a silent join failure here produces a model with an empty
mechanism channel and an otherwise normal-looking accuracy, which is the single
hardest failure in this pipeline to notice from the outputs.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess

__all__ = ["have_amrfinder", "run_amrfinder", "validate_amrfinder"]

REQUIRED_COLUMNS = ("Protein id", "Element symbol", "Element type",
                    "Element subtype", "Class", "Subclass")
# AMRFinderPlus renamed several columns at 4.0; accept both spellings.
COLUMN_ALIASES = {
    "Protein identifier": "Protein id",
    "Gene symbol": "Element symbol",
    "Type": "Element type",
    "Subtype": "Element subtype",
}


def have_amrfinder() -> bool:
    return shutil.which("amrfinder") is not None


def run_amrfinder(faa_path: str, out_tsv: str, organism: str | None = None,
                  threads: int = 8, extra: list | None = None,
                  log=print) -> str:
    """Run AMRFinderPlus on the dereplicated protein FASTA."""
    if not have_amrfinder():
        raise RuntimeError(
            "amrfinder is not on PATH. Install it "
            "(conda install -c bioconda ncbi-amrfinderplus && amrfinder -u), "
            "or point annotate.amrfinder_tsv at an existing output produced "
            "from this pipeline's proteins.faa — it must be that file, because "
            "the join key is the FASTA header.")
    cmd = ["amrfinder", "-p", faa_path, "-o", out_tsv, "--threads", str(threads),
           "--plus"]
    if organism:
        cmd += ["--organism", organism]
    cmd += extra or []
    log("  " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    return out_tsv


def _normalise_header(row: dict) -> dict:
    return {COLUMN_ALIASES.get(k, k): v for k, v in row.items()}


def validate_amrfinder(tsv_path: str, cds_ids: set, log=print) -> dict:
    """Check the annotation joins onto the graph, and say so in numbers.

    Returns a summary dict. Raises when the join is empty, because every
    downstream mechanism read-out would then be measuring nothing.
    """
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(tsv_path)
    n_rows = n_join = n_point = n_amr = 0
    missing = []
    with open(tsv_path, newline="", encoding="utf-8-sig") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        first = True
        for raw in rdr:
            row = _normalise_header(raw)
            if first:
                absent = [c for c in ("Protein id", "Element symbol")
                          if c not in row]
                if absent:
                    raise ValueError(
                        f"{tsv_path}: missing column(s) {absent}. Columns "
                        f"found: {sorted(row)[:8]}. This does not look like "
                        f"AMRFinderPlus protein-mode output.")
                first = False
            n_rows += 1
            pid = (row.get("Protein id") or "").strip()
            if pid in cds_ids:
                n_join += 1
            elif len(missing) < 5:
                missing.append(pid)
            if (row.get("Element subtype") or "").strip().upper() == "POINT":
                n_point += 1
            if (row.get("Element type") or "").strip().upper() == "AMR":
                n_amr += 1

    frac = n_join / max(n_rows, 1)
    log(f"  {n_rows:,} annotation rows, {n_join:,} join onto a CDS node "
        f"({frac:.1%}); {n_amr:,} AMR, {n_point:,} POINT")
    if n_join == 0:
        raise RuntimeError(
            f"{tsv_path}: not one 'Protein id' matches a CDS node id "
            f"(examples: {missing}). AMRFinderPlus was run on a different "
            f"FASTA than this pipeline's proteins.faa. Re-run stage 03 on the "
            f"file stage 01 wrote — do not try to map the ids.")
    if frac < 0.95:
        log(f"  ! {1 - frac:.1%} of rows do not join. Unless you filtered the "
            f"protein set between stages 01 and 03, this is a mismatch.")
    return {"n_rows": n_rows, "n_joined": n_join, "n_amr": n_amr,
            "n_point": n_point, "join_fraction": round(frac, 4)}
