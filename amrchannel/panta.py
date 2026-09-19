"""Read PanTA gene clusters and translate them into CDS node space.

PanTA [1,2] infers the pan-genome directly from the same GFF files stage 01
reads: CD-HIT pre-clustering at 98 % identity and 70 % length, then an
all-against-all DIAMOND (or BLASTP) comparison, then Markov clustering. It
writes a Roary-style presence/absence spreadsheet.

**The join is not free, and this module exists because of that.** PanTA names
cluster members by their *locus tag* — an identifier of a feature in one
genome. This pipeline's nodes are *dereplicated sequences*, named by hash, so
one node stands for every isolate carrying that byte-identical protein. The two
namespaces are one-to-many in one direction and require a lookup in the other.
Stage 01 therefore records, for every CDS feature it reads, which node its
locus tag belongs to; this module uses that map and then *reports the match
rate* rather than assuming it worked. A silent join failure here gives every
CDS its own family, which looks like a very open pan-genome and is invisible in
any downstream number.

Two conflicts are possible and both are handled explicitly rather than by
whichever row happens to be read last:

* **One node, several clusters.** PanTA splits paralogs, so two isolates
  carrying an identical protein can land in different clusters. The node is
  assigned by majority of its locus tags, ties broken on the cluster name, and
  the count is reported.
* **A locus tag with no node.** Stage 01 drops features below its amino-acid
  floor; PanTA does not. Those members are skipped and counted.

[1] https://github.com/amromics/panta
[2] Le et al., Efficient inference of large prokaryotic pangenomes with PanTA.
    Genome Biology 25, 209 (2024). doi:10.1186/s13059-024-03362-z
"""

from __future__ import annotations

import collections
import csv
import glob
import gzip
import io
import os
import shutil
import subprocess

__all__ = ["find_presence_absence", "read_panta_clusters", "run_panta",
           "have_panta", "read_tsv_map", "ROARY_META_COLUMNS"]

# Roary's fixed metadata block, which PanTA follows. Matching on this set
# rather than on a column count keeps working if PanTA adds or drops one.
ROARY_META_COLUMNS = {
    "gene", "non-unique gene name", "annotation", "no. isolates",
    "no. sequences", "avg sequences per isolate", "genome fragment",
    "order within fragment", "accessory fragment",
    "accessory order with fragment", "qc", "min group size nuc",
    "max group size nuc", "avg group size nuc",
}

CANDIDATE_NAMES = (
    "gene_presence_absence.csv",
    "gene_presence_absence.csv.gz",
    "gene_presence_absence_roary.csv",
)


def have_panta() -> bool:
    return shutil.which("panta") is not None


def read_tsv_map(path: str, log=print) -> dict:
    """Read a two-column TSV with a header into ``{col0: col1}``."""
    out = {}
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is missing. It is written by stage 01; re-run stage 01 "
            f"before stage 02 (an old work/ directory from before this file "
            f"existed will not have it).")
    with open(path, encoding="utf-8", errors="replace") as fh:
        next(fh, None)
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0]:
                out[p[0]] = p[1]
    log(f"  {len(out):,} locus tags in {os.path.basename(path)}")
    return out


def run_panta(gff_dir: str, out_dir: str, threads: int = 8,
              identity: float = 0.70, glob_pat: str = "*.gff*",
              log=print) -> str:
    """Run ``panta main`` over ``gff_dir`` and return ``out_dir``.

    Only for convenience. A real cohort takes hours and belongs in a job
    script, so the normal path is to run PanTA yourself and point
    ``--panta-dir`` at its output; this wrapper exists so the pipeline is
    runnable end to end on a small test set.
    """
    if not have_panta():
        raise RuntimeError(
            "panta is not on PATH. Install it "
            "(https://github.com/amromics/panta), or run it separately and "
            "pass --panta-dir pointing at its output directory.")
    files = sorted(glob.glob(os.path.join(gff_dir, glob_pat)))
    files = [f for f in files if not f.endswith((".fna", ".fasta", ".fa"))]
    if not files:
        raise FileNotFoundError(f"no annotation files matched "
                                f"{gff_dir}/{glob_pat}")
    os.makedirs(out_dir, exist_ok=True)
    cmd = ["panta", "main", "-o", out_dir, "-t", str(threads),
           "-i", str(identity), "-g"] + files
    log(f"  panta main on {len(files)} genomes -> {out_dir}")
    log("  " + " ".join(cmd[:9]) + f" ... ({len(files)} files)")
    subprocess.run(cmd, check=True)
    return out_dir


def _open(path: str):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8-sig",
                                errors="replace", newline="")
    return open(path, newline="", encoding="utf-8-sig", errors="replace")


def find_presence_absence(panta_dir: str) -> str:
    """Locate PanTA's presence/absence spreadsheet under ``panta_dir``."""
    for name in CANDIDATE_NAMES:
        for depth in ("", "*/", "*/*/"):
            hits = sorted(glob.glob(os.path.join(panta_dir, depth + name)))
            if hits:
                return hits[0]
    listing = sorted(os.listdir(panta_dir))[:12] if os.path.isdir(panta_dir) \
        else ["<not a directory>"]
    raise FileNotFoundError(
        f"no presence/absence spreadsheet under {panta_dir}. Looked for "
        f"{', '.join(CANDIDATE_NAMES)} at up to two levels deep. The directory "
        f"holds: {listing}. Point --panta-dir at the directory PanTA was given "
        f"with -o (or -c for `panta add`).")


def read_panta_clusters(panta_dir: str, locus_to_cds: dict,
                        samples: set | None = None, log=print) -> tuple:
    """Return ``({family_id: [cds_id, ...]}, summary_dict)``.

    Parameters
    ----------
    panta_dir : str
        Directory PanTA wrote (its ``-o`` / ``-c`` argument).
    locus_to_cds : dict
        ``{locus_tag: cds_id}`` from stage 01's ``locus_map.tsv``. Both the
        GFF ``ID`` and ``locus_tag`` attributes are registered there, because
        which one a pan-genome tool echoes back is not guaranteed.
    samples : set, optional
        Expected isolate names; used only to report column mismatches.
    """
    path = find_presence_absence(panta_dir)
    log(f"  reading {path}")

    with _open(path) as fh:
        rdr = csv.reader(fh)
        header = next(rdr, None)
        if not header:
            raise ValueError(f"{path} is empty")
        iso_cols = [i for i, h in enumerate(header)
                    if h.strip().lower() not in ROARY_META_COLUMNS]
        # The first column is the cluster name even when it is called
        # something other than "Gene".
        if 0 in iso_cols:
            iso_cols.remove(0)
        if not iso_cols:
            raise ValueError(
                f"{path}: every column matched the Roary metadata block, so "
                f"there are no isolate columns. Header: {header[:16]}")
        iso_names = [header[i].strip() for i in iso_cols]
        log(f"  {len(header) - len(iso_cols)} metadata columns, "
            f"{len(iso_cols)} isolate columns")

        if samples:
            unknown = [n for n in iso_names if n not in samples]
            missing = sorted(samples - set(iso_names))
            if unknown:
                log(f"  ! {len(unknown)} isolate column(s) are not in the "
                    f"cohort, e.g. {unknown[:3]}")
            if missing:
                log(f"  ! {len(missing)} cohort isolate(s) have no column, "
                    f"e.g. {missing[:3]}. They will carry no family edges.")

        votes = collections.defaultdict(collections.Counter)
        n_rows = n_members = n_hit = 0
        unmatched = []
        for row in rdr:
            if not row or len(row) <= max(iso_cols):
                continue
            n_rows += 1
            fam = (row[0] or "").strip() or f"cluster_{n_rows:06d}"
            for i in iso_cols:
                cell = (row[i] or "").strip()
                if not cell:
                    continue
                # Roary separates paralogs within one cell by tab; PanTA has
                # also been seen to use a space or a semicolon.
                for tag in cell.replace(";", "\t").replace(" ", "\t").split("\t"):
                    tag = tag.strip()
                    if not tag:
                        continue
                    n_members += 1
                    cid = locus_to_cds.get(tag)
                    if cid is None:
                        if len(unmatched) < 5:
                            unmatched.append(tag)
                        continue
                    n_hit += 1
                    votes[cid][fam] += 1

    frac = n_hit / max(n_members, 1)
    log(f"  {n_rows:,} clusters, {n_members:,} members, {n_hit:,} resolved to "
        f"a CDS node ({frac:.1%})")
    if n_hit == 0:
        raise RuntimeError(
            f"{path}: not one cluster member matched a locus tag from stage 01 "
            f"(examples: {unmatched}). PanTA was run on different GFF files "
            f"than stage 01 read, or on a different annotation of the same "
            f"genomes. Re-run PanTA on the files in your gff_dir — do not try "
            f"to map the identifiers.")
    if frac < 0.90:
        log(f"  ! {1 - frac:.1%} of members did not resolve. Stage 01 drops "
            f"CDS below its amino-acid floor while PanTA does not, so a few "
            f"percent is expected; more than that means the two stages read "
            f"different files.")

    fams = collections.defaultdict(list)
    n_conflict = 0
    for cid, counter in votes.items():
        if len(counter) > 1:
            n_conflict += 1
        # majority, then the cluster name, so the result does not depend on
        # dictionary or file order
        fam = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        fams[fam].append(cid)

    if n_conflict:
        log(f"  {n_conflict:,} node(s) ({n_conflict / len(votes):.1%}) were "
            f"claimed by more than one cluster — PanTA splits paralogs while "
            f"this pipeline dereplicates identical proteins. Assigned by "
            f"majority of locus tags, ties broken on cluster name.")

    sizes = sorted((len(v) for v in fams.values()), reverse=True)
    summary = {
        "source": path,
        "n_clusters_in_file": n_rows,
        "n_members": n_members,
        "n_members_resolved": n_hit,
        "member_match_fraction": round(frac, 4),
        "n_families": len(fams),
        "n_nodes_assigned": len(votes),
        "n_nodes_multi_cluster": n_conflict,
        "largest_family": sizes[0] if sizes else 0,
        "n_singleton_families": sum(1 for s in sizes if s == 1),
        "n_isolate_columns": len(iso_cols),
    }
    log(f"  -> {len(fams):,} families over {len(votes):,} CDS nodes")
    return dict(fams), summary
