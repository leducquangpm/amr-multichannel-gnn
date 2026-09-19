#!/usr/bin/env python3
"""Stage 02 — unique CDS -> gene families.

Output: work/clusters_to_seqhashes.json  {family_id: [cds_id, ...]}

Three backends. They are not interchangeable, and the summary records which
one ran so a results directory always says how its families were made.

``panta``   (what the study used)
    Read the pan-genome PanTA already inferred from the same GFF files. PanTA
    does CD-HIT pre-clustering, an all-against-all DIAMOND comparison and
    Markov clustering, and writes a Roary-style presence/absence spreadsheet.
    Point ``--panta-dir`` at the directory PanTA was given with ``-o``; or
    pass ``--run-panta`` and this stage will invoke it (small cohorts only —
    a real one takes hours and belongs in a job script).

    PanTA names cluster members by *locus tag*. Nodes here are dereplicated
    sequences named by hash, so the two namespaces need a join; stage 01
    writes ``work/locus_map.tsv`` for exactly that, and
    ``amrchannel/panta.py`` reports the match rate instead of assuming it
    worked. A silent join failure gives every CDS its own family — which
    looks like a very open pan-genome and shows up nowhere downstream.

``mmseqs``
    ``mmseqs easy-cluster`` on the protein set. A reasonable substitute when
    PanTA output is not at hand, but the families are not the study's.

``gene_name``
    Group by the GFF ``gene=`` attribute. Needs nothing installed and is
    *not* equivalent — see amrchannel/cluster.py. For getting the pipeline
    moving, never for a number that goes in a paper.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amrchannel.cluster import cluster_families, have_mmseqs      # noqa: E402
from amrchannel.panta import (find_presence_absence, have_panta,  # noqa: E402
                              read_panta_clusters, read_tsv_map, run_panta)


def read_faa(path):
    seqs, cid, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if cid:
                    seqs[cid] = "".join(buf)
                cid, buf = line[1:].strip().split()[0], []
            else:
                buf.append(line.strip())
    if cid:
        seqs[cid] = "".join(buf)
    return seqs


def read_samples(work_dir):
    out = set()
    p = os.path.join(work_dir, "sample_cds.tsv")
    if not os.path.exists(p):
        return out
    with open(p) as fh:
        next(fh, None)
        for line in fh:
            s = line.split("\t", 1)[0]
            if s:
                out.add(s)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "panta", "mmseqs", "gene_name"])
    ap.add_argument("--panta-dir",
                    help="directory PanTA wrote (its -o / -c argument)")
    ap.add_argument("--run-panta", action="store_true",
                    help="run `panta main` here instead of reading an existing "
                         "output directory; needs --gff-dir")
    ap.add_argument("--gff-dir", help="only with --run-panta")
    ap.add_argument("--identity", type=float, default=0.70,
                    help="PanTA -i (default 0.70, PanTA's own default)")
    ap.add_argument("--min-seq-id", type=float, default=0.90,
                    help="mmseqs backend only")
    ap.add_argument("--coverage", type=float, default=0.80,
                    help="mmseqs backend only")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)

    prots = read_faa(os.path.join(a.work_dir, "proteins.faa"))

    backend = a.backend
    if backend == "auto":
        if a.panta_dir or a.run_panta:
            backend = "panta"
        elif have_mmseqs():
            backend = "mmseqs"
        else:
            backend = "gene_name"
        print(f"stage 02: backend auto -> {backend}")
    if backend == "panta" and not (a.panta_dir or a.run_panta):
        print("!! backend=panta needs --panta-dir (the directory PanTA wrote) "
              "or --run-panta with --gff-dir")
        return 2
    if a.run_panta and not a.gff_dir:
        print("!! --run-panta needs --gff-dir")
        return 2

    extra = {}
    if backend == "panta":
        panta_dir = a.panta_dir or os.path.join(a.work_dir, "panta")
        if a.run_panta:
            if not have_panta():
                print("!! --run-panta but panta is not on PATH. Install it "
                      "(https://github.com/amromics/panta) or run it "
                      "separately and pass --panta-dir.")
                return 2
            run_panta(a.gff_dir, panta_dir, threads=a.threads,
                      identity=a.identity)
        else:
            find_presence_absence(panta_dir)   # fail now, not after the read
        locus_to_cds = read_tsv_map(
            os.path.join(a.work_dir, "locus_map.tsv"))
        fams, extra = read_panta_clusters(
            panta_dir, locus_to_cds, samples=read_samples(a.work_dir))
        placed = {c for v in fams.values() for c in v}
        orphan = [c for c in prots if c not in placed]
        if orphan:
            print(f"  {len(orphan):,}/{len(prots):,} CDS node(s) "
                  f"({len(orphan) / len(prots):.1%}) are in no PanTA cluster; "
                  f"each becomes its own family.")
            for c in orphan:
                fams[f"unclustered:{c}"] = [c]
        extra["n_nodes_unclustered"] = len(orphan)
        extra["identity"] = a.identity if a.run_panta else None
    else:
        gene_of = {}
        gp = os.path.join(a.work_dir, "cds_gene.tsv")
        if os.path.exists(gp):
            with open(gp) as fh:
                next(fh, None)
                for line in fh:
                    p = line.rstrip("\n").split("\t")
                    if len(p) >= 2:
                        gene_of[p[0]] = p[1]
        fams = cluster_families(prots, backend=backend,
                                min_seq_id=a.min_seq_id, coverage=a.coverage,
                                threads=a.threads, gene_of=gene_of)

    out = os.path.join(a.work_dir, "clusters_to_seqhashes.json")
    with open(out, "w") as fh:
        json.dump(fams, fh)
    sizes = sorted((len(v) for v in fams.values()), reverse=True)
    summary = {"backend": backend, "n_sequences": len(prots),
               "n_families": len(fams),
               "largest_family": sizes[0] if sizes else 0,
               "n_singleton_families": sum(1 for s in sizes if s == 1),
               "min_seq_id": a.min_seq_id if backend == "mmseqs" else None}
    summary.update({k: v for k, v in extra.items() if k not in summary})
    with open(os.path.join(a.work_dir, "stage02_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"  {len(prots):,} CDS nodes -> {len(fams):,} families "
          f"(largest {summary['largest_family']:,}, "
          f"{summary['n_singleton_families']:,} singletons)")
    print(f"  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
