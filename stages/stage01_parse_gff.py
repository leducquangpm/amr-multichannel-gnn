#!/usr/bin/env python3
"""Stage 01 — GFF3 (+ genome FASTA) -> dereplicated CDS set and carriage table.

Outputs (all under ``work/``):

  proteins.faa        one record per UNIQUE protein, header = CDS node id.
                      This exact file is what stage 03 annotates, which is why
                      AMRFinderPlus's 'Protein id' comes back as a node id.
  sequences.json      {cds_id: nucleotide sequence}, input to stage 04.
  sample_cds.tsv      sample, cds_id, copy_number — the carriage table.
  cds_gene.tsv        cds_id, gene name — used by the gene_name clustering
                      fallback and for human inspection.
  locus_map.tsv       locus_tag, cds_id — the bridge to any pan-genome tool.
                      PanTA, Roary and Panaroo all name cluster members by
                      locus tag, while nodes here are dereplicated sequences,
                      so the join needs this table. Both the GFF `ID` and
                      `locus_tag` attributes are registered, because which one
                      a tool echoes back is not guaranteed.
  stage01_summary.json

Copy number is the number of times a sample carries a byte-identical protein.
Assemblies rarely resolve true copy number, so this counts annotation hits; the
model's evidence term uses log2(1 + copy number), so a duplicated hit adds one
unit rather than doubling anything.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amrchannel.gff import parse_gff            # noqa: E402
from amrchannel.seqhash import seqhash          # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gff-dir", required=True,
                    help="directory of .gff/.gff3 files, optionally gzipped")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--table", type=int, default=11)
    ap.add_argument("--min-aa", type=int, default=20)
    ap.add_argument("--glob", default="*.gff*")
    a = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(a.gff_dir, a.glob)))
    files = [f for f in files if not f.endswith((".fna", ".fasta", ".fa"))]
    if not files:
        print(f"!! no annotation files matched {a.gff_dir}/{a.glob}")
        return 2
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"stage 01: {len(files)} annotated genomes")

    prot_of_id: dict = {}
    dna_of_id: dict = {}
    gene_of_id: dict = {}
    locus_of_id: dict = {}          # locus tag / GFF ID -> cds_id
    locus_clash = 0
    carriage = collections.Counter()
    per_sample = collections.Counter()
    n_cds = 0
    samples = []

    for i, path in enumerate(files, 1):
        sample = None
        try:
            recs = list(parse_gff(path, sample=sample, table=a.table,
                                  min_aa=a.min_aa))
        except (FileNotFoundError, KeyError) as exc:
            print(f"  !! {os.path.basename(path)}: {exc}")
            return 3
        if not recs:
            print(f"  !! {os.path.basename(path)}: no CDS features passed the "
                  f"{a.min_aa}-aa floor — is this an annotation GFF?")
            return 3
        sample = recs[0].sample
        samples.append(sample)
        for r in recs:
            cid = seqhash(r.protein, "protein")
            prot_of_id.setdefault(cid, r.protein)
            dna_of_id.setdefault(cid, r.dna)
            if r.gene and cid not in gene_of_id:
                gene_of_id[cid] = r.gene
            for tag in (r.locus_tag, r.gff_id):
                if not tag:
                    continue
                prev = locus_of_id.setdefault(tag, cid)
                if prev != cid:
                    locus_clash += 1
            carriage[(sample, cid)] += 1
            n_cds += 1
        per_sample[sample] = len(recs)
        if i % 100 == 0 or i == len(files):
            print(f"  {i}/{len(files)} genomes · {len(prot_of_id):,} unique CDS")

    dup = len(samples) - len(set(samples))
    if dup:
        print(f"  !! {dup} duplicate sample name(s); file stems must be unique")
        return 3

    faa = os.path.join(a.out_dir, "proteins.faa")
    with open(faa, "w") as fh:
        for cid, p in prot_of_id.items():
            fh.write(f">{cid}\n{p}\n")
    with open(os.path.join(a.out_dir, "sequences.json"), "w") as fh:
        json.dump(dna_of_id, fh)
    with open(os.path.join(a.out_dir, "sample_cds.tsv"), "w") as fh:
        fh.write("sample\tcds_id\tcopy_number\n")
        for (s, c), n in carriage.items():
            fh.write(f"{s}\t{c}\t{n}\n")
    with open(os.path.join(a.out_dir, "cds_gene.tsv"), "w") as fh:
        fh.write("cds_id\tgene\n")
        for cid in prot_of_id:
            fh.write(f"{cid}\t{gene_of_id.get(cid, '')}\n")
    with open(os.path.join(a.out_dir, "locus_map.tsv"), "w") as fh:
        fh.write("locus_tag\tcds_id\n")
        for tag, cid in locus_of_id.items():
            fh.write(f"{tag}\t{cid}\n")

    named = sum(1 for c in prot_of_id if gene_of_id.get(c))
    summary = {
        "n_genomes": len(files),
        "n_cds_features": n_cds,
        "n_unique_cds": len(prot_of_id),
        "n_carriage_edges": len(carriage),
        "mean_cds_per_genome": round(n_cds / len(files), 1),
        "frac_cds_with_gene_name": round(named / max(len(prot_of_id), 1), 4),
        "n_locus_tags": len(locus_of_id),
        "n_locus_tag_clashes": locus_clash,
        "translation_table": a.table,
        "min_aa": a.min_aa,
    }
    with open(os.path.join(a.out_dir, "stage01_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)

    print(f"  {n_cds:,} CDS features -> {len(prot_of_id):,} unique proteins "
          f"({n_cds / max(len(prot_of_id), 1):.1f}x redundancy)")
    print(f"  {len(carriage):,} carriage edges")
    print(f"  {len(locus_of_id):,} locus tags mapped to nodes"
          + (f"  ! {locus_clash:,} tag(s) claimed by two different nodes"
             if locus_clash else ""))
    if locus_clash:
        print("    A locus tag must identify one feature. Two nodes claiming "
              "one tag means the annotation reuses tags across genomes, which "
              "will corrupt any pan-genome join. Re-annotate with unique "
              "locus tags before going further.")
    print(f"  {named:,}/{len(prot_of_id):,} unique CDS carry a gene name "
          f"({named / max(len(prot_of_id), 1):.0%})")
    if summary["mean_cds_per_genome"] < 1000:
        print("  ! under 1000 CDS per genome on average. For a typical "
              "bacterial draft assembly that means truncated input or the "
              "wrong feature type, not a small genome.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
