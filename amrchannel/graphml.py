"""Write the sample--CDS carriage graph in the shape the model stage reads.

The modelling code released with this pipeline is the code that produced the
published numbers, unchanged. It reads one GraphML file holding sample nodes,
CDS nodes and the carriage edges between them, so this module writes exactly
that and nothing else. Keeping the modelling stage byte-identical to the study
is worth one serialisation step: a rewritten loader would be a second
implementation nobody has checked against the first.

The file is written by streaming, never assembled in memory: a real cohort has
of the order of ten million carriage edges.
"""

from __future__ import annotations

import gzip
import os
from typing import Iterable, Tuple

__all__ = ["write_carriage_graphml"]

_HEADER = """<?xml version="1.0" encoding="UTF-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="kind" for="node" attr.name="kind" attr.type="string"/>
  <key id="cn" for="edge" attr.name="copy_number" attr.type="double"/>
  <graph id="pangenome" edgedefault="undirected">
"""
_FOOTER = "  </graph>\n</graphml>\n"


def _esc(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def write_carriage_graphml(path: str, samples: Iterable[str],
                           cds_ids: Iterable[str],
                           edges: Iterable[Tuple[str, str, float]],
                           log=print) -> str:
    """Write ``path``; ``edges`` yields ``(sample, cds_id, copy_number)``.

    Gzips when ``path`` ends with ``.gz``.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    opener = (lambda p: gzip.open(p, "wt", encoding="utf-8")) \
        if path.endswith(".gz") else (lambda p: open(p, "w", encoding="utf-8"))

    n_s = n_c = n_e = 0
    with opener(path) as fh:
        fh.write(_HEADER)
        for s in samples:
            fh.write(f'    <node id="{_esc(s)}"><data key="kind">sample</data>'
                     f'</node>\n')
            n_s += 1
        for c in cds_ids:
            fh.write(f'    <node id="{_esc(c)}"><data key="kind">cds</data>'
                     f'</node>\n')
            n_c += 1
        for s, c, cn in edges:
            fh.write(f'    <edge source="{_esc(s)}" target="{_esc(c)}">'
                     f'<data key="cn">{float(cn):g}</data></edge>\n')
            n_e += 1
        fh.write(_FOOTER)
    log(f"  {path}: {n_s:,} sample nodes, {n_c:,} CDS nodes, {n_e:,} edges")
    if n_e == 0:
        raise RuntimeError(
            "wrote a graph with no carriage edges — every downstream read-out "
            "would be empty. Check that stage 01 produced sample_cds.tsv.")
    return path
