#!/usr/bin/env python3
"""Stand-in for AMRFinderPlus, for offline testing ONLY.

Emits the columns the pipeline reads, for the fixture's planted determinants.
It knows the answer because the fixture generator planted it. Never point this
at real data: it would hand the model a curated catalogue that is not curated.
"""
import argparse, json, os, sys


def read_faa(path):
    seqs, cid, buf = {}, None, []
    for line in open(path):
        if line.startswith(">"):
            if cid: seqs[cid] = "".join(buf)
            cid, buf = line[1:].strip().split()[0], []
        else: buf.append(line.strip())
    if cid: seqs[cid] = "".join(buf)
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--fixture", required=True)
    a = ap.parse_args()
    gene_of = {}
    for line in open(os.path.join(a.work_dir, "cds_gene.tsv")):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2 and p[0] != "cds_id": gene_of[p[0]] = p[1]
    truth = json.load(open(os.path.join(a.fixture, "fixture_truth.json")))
    seqs = json.load(open(os.path.join(a.work_dir, "sequences.json")))

    rows = []
    for cid, gene in gene_of.items():
        dna = seqs.get(cid, "")
        if gene == "gyrA":
            is_mut = dna == truth["gyrA_resistant_allele"]
            rows.append((cid, "gyrA_S83L" if is_mut else "gyrA", "AMR",
                         "POINT" if is_mut else "AMR",
                         "QUINOLONE", "CIPROFLOXACIN"))
        elif gene == "parC" and dna == truth.get("parC_resistant_allele"):
            rows.append((cid, "parC_S80I", "AMR", "POINT",
                         "QUINOLONE", "CIPROFLOXACIN"))
        elif gene == "blaX":
            rows.append((cid, "blaTEM-1", "AMR", "AMR", "BETA-LACTAM",
                         "AMPICILLIN"))
    out = os.path.join(a.work_dir, "amrfinder_output.tsv")
    with open(out, "w") as fh:
        fh.write("Protein id\tElement symbol\tElement type\tElement subtype\t"
                 "Class\tSubclass\n")
        for r in rows: fh.write("\t".join(r) + "\n")
    print(f"fake_amrfinder: {len(rows)} rows -> {out}")
    print("  THIS IS A TEST STUB, NOT AMRFinderPlus.")


if __name__ == "__main__":
    main()
