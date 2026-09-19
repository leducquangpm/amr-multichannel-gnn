"""Stable identifiers for unique coding sequences.

The whole pipeline hangs on one contract: **the CDS node id is the sequence
hash, and it is also the FASTA header handed to AMRFinderPlus**, so the
annotator's ``Protein id`` column comes back as the node id with no mapping
step in between. Every mapping step between an annotation and a graph node is
a chance to attach a resistance call to the wrong allele, silently. There is no
mapping step here because there is nothing to map.

Two consequences worth stating plainly:

* Identifiers are a property of the *sequence*, not of the run. Two isolates
  carrying a byte-identical protein collapse to one node, which is what makes
  the graph allele-level rather than gene-level.
* Identifiers are NOT comparable with a previous project's ids unless that
  project used the same normalisation and the same hash. Re-running the
  pipeline from GFF creates a self-consistent id space; it does not reproduce
  someone else's.
"""

from __future__ import annotations

import hashlib
import re

__all__ = ["normalise_protein", "normalise_dna", "seqhash", "HASH_LEN"]

HASH_LEN = 16  # 64 bits of SHA-256, hex-encoded

_WS = re.compile(r"\s+")


def normalise_protein(seq: str) -> str:
    """Upper-case, strip whitespace, drop a single trailing stop codon.

    Prokka, Bakta and Prodigal disagree about whether the terminal ``*`` is
    part of the translation. Left alone, that single character splits what is
    biologically one allele into two nodes for a subset of the cohort, which
    then looks like allele diversity in every downstream count.
    """
    s = _WS.sub("", seq).upper()
    if s.endswith("*"):
        s = s[:-1]
    return s


def normalise_dna(seq: str) -> str:
    """Upper-case and strip whitespace. Nothing else.

    Deliberately does not reverse-complement: strand is handled where it
    belongs, in the canonical k-mer encoding of :mod:`amrchannel.features`.
    """
    return _WS.sub("", seq).upper()


def seqhash(seq: str, kind: str = "protein") -> str:
    """Return the node id for a sequence.

    Parameters
    ----------
    seq : str
        Amino-acid or nucleotide sequence.
    kind : {"protein", "dna"}
        Selects the normalisation. The kind is mixed into the digest, so a
        protein and a nucleotide sequence that happen to normalise to the same
        string cannot collide.
    """
    if kind == "protein":
        norm = normalise_protein(seq)
    elif kind == "dna":
        norm = normalise_dna(seq)
    else:
        raise ValueError(f"kind must be 'protein' or 'dna', got {kind!r}")
    if not norm:
        raise ValueError("refusing to hash an empty sequence")
    digest = hashlib.sha256(f"{kind}:{norm}".encode("ascii", "ignore")).hexdigest()
    return digest[:HASH_LEN]
