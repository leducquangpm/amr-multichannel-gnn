"""Unique CDS -> gene families.

Families are the unit at which core-gene filtering operates and the unit the
``family -> cds`` encoder relation carries, so getting them wrong changes both
what survives filtering and what the model can generalise across.

Two backends, and the choice is not cosmetic:

``mmseqs``
    ``mmseqs easy-cluster`` on the protein set. This is what the paper used and
    what a reviewer will expect: sequence-identity clustering with no
    dependence on how any particular annotator names genes.

``gene_name``
    Group by the ``gene=`` attribute in the GFF. Runs anywhere, needs nothing
    installed, and is *not equivalent*: every CDS the annotator left unnamed
    becomes its own family, which in a typical Prokka run is a third of the
    pan-genome. Use it to get the pipeline moving, never to produce a number
    that goes in a paper. The stage says so in its output rather than leaving
    it to the reader to notice.
"""

from __future__ import annotations

import collections
import os
import shutil
import subprocess
import tempfile

__all__ = ["cluster_families", "have_mmseqs"]


def have_mmseqs() -> bool:
    return shutil.which("mmseqs") is not None


def _write_faa(seqs: dict, path: str) -> None:
    with open(path, "w") as fh:
        for cid, s in seqs.items():
            fh.write(f">{cid}\n{s}\n")


def cluster_families(proteins: dict, backend: str = "mmseqs",
                     min_seq_id: float = 0.90, coverage: float = 0.80,
                     threads: int = 8, gene_of: dict | None = None,
                     tmp_root: str | None = None, log=print) -> dict:
    """Return ``{family_id: [cds_id, ...]}``.

    Parameters
    ----------
    proteins : dict
        ``{cds_id: protein_sequence}``.
    backend : {"mmseqs", "gene_name"}
    gene_of : dict, optional
        ``{cds_id: gene_name}``; required by the ``gene_name`` backend.
    """
    if backend == "mmseqs":
        if not have_mmseqs():
            raise RuntimeError(
                "backend='mmseqs' but mmseqs is not on PATH. Install MMseqs2 "
                "(conda install -c bioconda mmseqs2), or set "
                "cluster.backend: gene_name in the config and accept that the "
                "families are annotation-derived, not sequence-derived.")
        return _cluster_mmseqs(proteins, min_seq_id, coverage, threads,
                               tmp_root, log)
    if backend == "gene_name":
        if gene_of is None:
            raise ValueError("backend='gene_name' needs gene_of")
        return _cluster_gene_name(proteins, gene_of, log)
    raise ValueError(f"unknown clustering backend {backend!r}")


def _cluster_mmseqs(proteins, min_seq_id, coverage, threads, tmp_root, log):
    tmp = tempfile.mkdtemp(prefix="amrch_mmseqs_", dir=tmp_root)
    try:
        faa = os.path.join(tmp, "proteins.faa")
        _write_faa(proteins, faa)
        pref = os.path.join(tmp, "clu")
        cmd = ["mmseqs", "easy-cluster", faa, pref, os.path.join(tmp, "work"),
               "--min-seq-id", str(min_seq_id), "-c", str(coverage),
               "--cov-mode", "0", "--threads", str(threads), "-v", "1"]
        log("  " + " ".join(cmd))
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        fams = collections.defaultdict(list)
        with open(pref + "_cluster.tsv") as fh:
            for line in fh:
                rep, member = line.rstrip("\n").split("\t")[:2]
                fams[rep].append(member)
        log(f"  mmseqs: {len(proteins):,} sequences -> {len(fams):,} families")
        return dict(fams)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _cluster_gene_name(proteins, gene_of, log):
    fams = collections.defaultdict(list)
    n_unnamed = 0
    for cid in proteins:
        g = (gene_of.get(cid) or "").strip()
        if g:
            fams[f"gene:{g}"].append(cid)
        else:
            fams[f"singleton:{cid}"].append(cid)
            n_unnamed += 1
    frac = n_unnamed / max(len(proteins), 1)
    log(f"  gene_name: {len(proteins):,} sequences -> {len(fams):,} families")
    log(f"  ! {n_unnamed:,} ({frac:.0%}) had no gene name and became singleton "
        f"families.")
    if frac > 0.10:
        log("  ! Above 10 % singletons the family layer carries little "
            "information and core-gene filtering will under-remove. Results "
            "from this backend are not comparable with the published ones.")
    return dict(fams)
