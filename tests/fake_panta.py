#!/usr/bin/env python3
"""Write a Roary-style presence/absence spreadsheet like PanTA's, for the test.

PanTA itself is a real pan-genome inference and is not something a unit test
should run. What the test has to cover is the part of stage 02 that can
silently go wrong: the join between PanTA's namespace (locus tags, one row per
cluster, one column per isolate) and this pipeline's namespace (dereplicated
sequences named by hash). So this stub emits exactly that file shape, with the
members named by locus tag, straight from the fixture's GFF files.

The clustering it "infers" is grouping by gene name — correct by construction
on the fixture, because the fixture plants the gene names. Two wrinkles are
planted deliberately, because both occur in real PanTA output and both are
handled by amrchannel/panta.py:

  --paralogs    puts two locus tags in one cell, tab-separated, for one
                isolate — the shape Roary uses for split paralogs.
  --phantom     adds a member whose locus tag stage 01 never registered, the
                way a CDS below stage 01's amino-acid floor still appears in
                PanTA's output. The match rate then lands below 100 %, which
                is what a real run looks like, and the reporting path that
                distinguishes "a few percent" from "the join is broken" is
                actually exercised.
"""
import argparse
import collections
import csv
import glob
import os

META = ["Gene", "Non-unique Gene name", "Annotation", "No. isolates",
        "No. sequences", "Avg sequences per isolate", "Genome Fragment",
        "Order within Fragment", "Accessory Fragment",
        "Accessory Order with Fragment", "QC", "Min group size nuc",
        "Max group size nuc", "Avg group size nuc"]


def read_gff_tags(path):
    """Yield (gene, locus_tag) for every CDS line."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("##FASTA"):
                break
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "CDS":
                continue
            attrs = dict(p.split("=", 1) for p in f[8].rstrip(";").split(";")
                         if "=" in p)
            yield attrs.get("gene", ""), attrs.get("locus_tag",
                                                   attrs.get("ID", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gff-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--paralogs", action="store_true", default=True)
    ap.add_argument("--phantom", action="store_true", default=True)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.gff_dir, "*.gff*")))
    files = [f for f in files if not f.endswith((".fna", ".fasta", ".fa"))]
    if not files:
        raise SystemExit(f"no GFF under {a.gff_dir}")

    samples = []
    cells = collections.defaultdict(dict)      # gene -> {sample: [tags]}
    for path in files:
        sid = os.path.basename(path).split(".")[0]
        samples.append(sid)
        for gene, tag in read_gff_tags(path):
            if not gene or not tag:
                continue
            cells[gene].setdefault(sid, []).append(tag)

    # One isolate gets its core00 locus tag duplicated into the cell, the way
    # Roary writes a split paralog. stage 02 must count it once, not split the
    # node across two clusters.
    if a.paralogs and "core00" in cells and samples:
        s0 = samples[0]
        tags = cells["core00"].get(s0)
        if tags:
            cells["core00"][s0] = tags + tags

    # A member stage 01 never saw. Stage 01 drops CDS below its amino-acid
    # floor while PanTA does not, so a real run never matches 100 %.
    if a.phantom and len(samples) > 1:
        cells["short_fragment"] = {samples[1]: [f"{samples[1]}_9999"]}

    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, "gene_presence_absence.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(META + samples)
        for gene in sorted(cells):
            per = cells[gene]
            n_seq = sum(len(v) for v in per.values())
            row = [gene, "", f"synthetic {gene}", len(per), n_seq,
                   round(n_seq / max(len(per), 1), 2), 1, 1, "", "", "",
                   0, 0, 0]
            row += ["\t".join(per.get(s, [])) for s in samples]
            w.writerow(row)

    print(f"fake PanTA: {len(cells)} clusters x {len(samples)} isolates -> {out}")


if __name__ == "__main__":
    main()
