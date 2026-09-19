"""GFF3 -> coding sequences.

Accepts the two shapes annotation pipelines actually emit:

1. A GFF3 with an embedded ``##FASTA`` section (Prokka, Bakta default).
2. A GFF3 next to its own ``.fna``/``.fasta`` genome file (Bakta ``--output``
   layouts, NCBI downloads).

Both give the same thing: for every CDS feature, the nucleotide sequence cut
from the contig, and its translation.

Why translate here rather than trust the annotator? Because ``/translation``
qualifiers are absent from plain GFF3, and because a translation produced with
a table the caller chose is reproducible while one inherited from whichever
tool wrote the file is not. The translation table is a config value, not a
constant, since 11 is right for most bacteria and wrong for some.
"""

from __future__ import annotations

import gzip
import io
import os
import re
from dataclasses import dataclass, field
from typing import Iterator

__all__ = ["CDS", "parse_gff", "translate", "REVCOMP"]

# ── genetic code, table 11 (bacterial) ───────────────────────────────────
_BASES = "TCAG"
_AAS = ("FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")
CODON_TABLE = {
    a + b + c: _AAS[i]
    for i, (a, b, c) in enumerate(
        (x, y, z) for x in _BASES for y in _BASES for z in _BASES)
}
# Table 11 alternative starts are all read as M when they open a CDS.
ALT_STARTS = {"TTG", "CTG", "ATT", "ATC", "ATA", "ATG", "GTG"}

REVCOMP = str.maketrans("ACGTNacgtnRYKMSWBDHVrykmswbdhv",
                        "TGCANtgcanYRMKSWVHDByrmkswvhdb")


@dataclass
class CDS:
    """One coding feature, with sequence."""
    sample: str
    contig: str
    start: int          # 1-based inclusive, as in GFF
    end: int            # 1-based inclusive
    strand: str         # '+' or '-'
    locus_tag: str
    gff_id: str         # the GFF ID attribute; pan-genome tools echo either
                        # this or locus_tag back as the cluster member name
    gene: str           # gene name from the annotation, '' when absent
    product: str
    dna: str
    protein: str = field(default="", repr=False)


def _open(path: str):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8",
                                errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _parse_attrs(field_9: str) -> dict:
    out = {}
    for part in field_9.rstrip(";").split(";"):
        if "=" not in part:
            continue
        k, _, v = part.partition("=")
        out[k.strip()] = v.strip()
    return out


def _read_contigs(gff_path: str, fasta_path: str | None) -> dict:
    """Return {contig_id: sequence}. Prefers the embedded FASTA."""
    contigs, name, chunks = {}, None, []
    with _open(gff_path) as fh:
        in_fasta = False
        for line in fh:
            if not in_fasta:
                if line.startswith("##FASTA"):
                    in_fasta = True
                continue
            if line.startswith(">"):
                if name is not None:
                    contigs[name] = "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if name is not None:
            contigs[name] = "".join(chunks)
    if contigs:
        return contigs

    if fasta_path is None or not os.path.exists(fasta_path):
        raise FileNotFoundError(
            f"{gff_path} has no ##FASTA section and no genome FASTA was found "
            f"beside it. CDS sequences cannot be recovered from coordinates "
            f"alone — supply the .fna, or re-export the GFF with sequence.")
    with _open(fasta_path) as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    contigs[name] = "".join(chunks)
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if name is not None:
            contigs[name] = "".join(chunks)
    return contigs


def translate(dna: str, table: int = 11, is_cds: bool = True) -> str:
    """Translate a CDS. Unknown codons become 'X'; a trailing stop is dropped."""
    if table != 11:
        raise NotImplementedError(
            "only translation table 11 is bundled; add the table you need to "
            "amrchannel/gff.py rather than silently using the wrong one")
    s = dna.upper()
    aas = []
    for i in range(0, len(s) - len(s) % 3, 3):
        codon = s[i:i + 3]
        if i == 0 and is_cds and codon in ALT_STARTS:
            aas.append("M")
            continue
        aas.append(CODON_TABLE.get(codon, "X"))
    prot = "".join(aas)
    return prot[:-1] if prot.endswith("*") else prot


def parse_gff(gff_path: str, sample: str | None = None,
              fasta_path: str | None = None, table: int = 11,
              feature_types: tuple = ("CDS",),
              min_aa: int = 20) -> Iterator[CDS]:
    """Yield :class:`CDS` records from one annotated genome.

    ``min_aa`` drops fragments shorter than a plausible protein. They are
    usually contig-edge truncations; kept, they become singleton nodes that
    inflate the pan-genome without ever carrying evidence.
    """
    if sample is None:
        base = os.path.basename(gff_path)
        for ext in (".gff3.gz", ".gff.gz", ".gff3", ".gff"):
            if base.endswith(ext):
                base = base[: -len(ext)]
                break
        sample = base
    if fasta_path is None:
        stem = re.sub(r"\.(gff3?|gff3?\.gz)$", "", gff_path)
        for ext in (".fna", ".fasta", ".fa", ".fna.gz", ".fasta.gz", ".fa.gz"):
            if os.path.exists(stem + ext):
                fasta_path = stem + ext
                break

    contigs = _read_contigs(gff_path, fasta_path)
    missing = set()

    with _open(gff_path) as fh:
        for line in fh:
            if line.startswith("##FASTA"):
                break
            if not line.strip() or line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] not in feature_types:
                continue
            contig, start, end, strand = f[0], int(f[3]), int(f[4]), f[6]
            seq = contigs.get(contig)
            if seq is None:
                missing.add(contig)
                continue
            dna = seq[start - 1:end]
            if strand == "-":
                dna = dna.translate(REVCOMP)[::-1]
            prot = translate(dna, table=table)
            if len(prot) < min_aa:
                continue
            attrs = _parse_attrs(f[8])
            yield CDS(
                sample=sample, contig=contig, start=start, end=end,
                strand=strand,
                locus_tag=attrs.get("locus_tag", attrs.get("ID", "")),
                gff_id=attrs.get("ID", ""),
                gene=attrs.get("gene", attrs.get("Name", "")),
                product=attrs.get("product", ""),
                dna=dna, protein=prot,
            )

    if missing:
        raise KeyError(
            f"{gff_path}: {len(missing)} contig id(s) in the annotation are "
            f"absent from the sequence, e.g. {sorted(missing)[:3]}. The GFF and "
            f"the FASTA are from different assemblies; every coordinate cut "
            f"from them would be wrong.")
