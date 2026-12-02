#!/usr/bin/env python3
"""Build a small synthetic cohort so the whole pipeline can be tested offline.

Not a biological simulation. It is a fixture with the properties the pipeline
must handle: a shared core, an accessory genome that tracks lineage, a curated
determinant whose carriage tracks the phenotype, and a decoy gene that tracks
the lineage but not the phenotype. If the pipeline cannot separate those two on
this fixture it will not separate them on real data either.
"""
import argparse, json, os, random

CODONS = ["GCT","CGT","AAT","GAT","TGT","CAA","GAA","GGT","CAT","ATT",
          "TTA","AAA","ATG","TTT","CCT","TCT","ACT","TGG","TAT","GTT"]

def gene(rng, n_codons):
    return "ATG" + "".join(rng.choice(CODONS) for _ in range(n_codons)) + "TAA"

def mutate(seq, rng, n):
    s = list(seq)
    for _ in range(n):
        i = rng.randrange(3, len(s) - 3)
        s[i] = rng.choice("ACGT")
    return "".join(s)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-samples", type=int, default=40)
    ap.add_argument("--n-core", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    gdir = os.path.join(a.out, "gff"); os.makedirs(gdir, exist_ok=True)

    core = {f"core{i:02d}": gene(rng, 120) for i in range(a.n_core)}
    gyrA = gene(rng, 200)                      # curated determinant carrier
    gyrA_mut = mutate(gyrA, rng, 1)            # the resistant allele
    blaX = gene(rng, 150)                      # acquired determinant
    decoy = gene(rng, 140)                     # lineage marker, no mechanism
    # Drawn from a second generator so the genes above stay byte-identical.
    rng2 = random.Random(a.seed + 1)
    parC = gene(rng2, 180)                     # second curated substitution,
    parC_mut = mutate(parC, rng2, 1)           # nested inside gyrA's carriers
    ompC = gene(rng2, 160)                     # porin: resistance by ABSENCE

    meta_rows, n_res = [], 0
    for i in range(a.n_samples):
        sid = f"SAMPLE{i:03d}"
        st = f"ST{(i % 4) + 1}"                # four lineages
        resistant = (i % 3 == 0)               # phenotype, NOT aligned to ST
        n_res += resistant
        feats = dict(core)
        feats["gyrA"] = gyrA_mut if resistant else gyrA
        if resistant and i % 2 == 0:
            feats["blaX"] = blaX
        if st in ("ST1", "ST2"):               # decoy tracks lineage only
            feats["decoy"] = decoy
        feats["parC"] = parC_mut if (resistant and i % 9 != 0) else parC
        if i % 5 != 0:                         # 8 of 40 genomes lose ompC
            feats["ompC"] = ompC
        for k in list(feats):
            if k.startswith("core") and rng.random() < 0.25:
                feats[k] = mutate(feats[k], rng, 1)

        contig, gff = [], []
        pos = 1
        for name, seq in feats.items():
            gff.append(("c1", pos, pos + len(seq) - 1, "+", name))
            contig.append(seq)
            pos += len(seq) + 30
            contig.append("N" * 30)
        full = "".join(contig)

        with open(os.path.join(gdir, f"{sid}.gff"), "w") as fh:
            fh.write("##gff-version 3\n")
            for j, (c, s, e, strand, name) in enumerate(gff):
                fh.write(f"{c}\tfixture\tCDS\t{s}\t{e}\t.\t{strand}\t0\t"
                         f"ID={sid}_{j:04d};locus_tag={sid}_{j:04d};"
                         f"gene={name};product=synthetic {name}\n")
            fh.write("##FASTA\n>c1\n")
            for k in range(0, len(full), 70):
                fh.write(full[k:k + 70] + "\n")
        meta_rows.append((sid, st, "R" if resistant else "S"))

    with open(os.path.join(a.out, "metadata.csv"), "w") as fh:
        fh.write("sample,ST,CIP\n")
        for sid, st, phen in meta_rows:
            fh.write(f"{sid},{st},{phen}\n")

    # AMRFinderPlus stand-in: filled by tests/fake_amrfinder.py once the CDS
    # ids exist, since the ids are hashes of the sequences produced above.
    with open(os.path.join(a.out, "fixture_truth.json"), "w") as fh:
        json.dump({"gyrA_resistant_allele": gyrA_mut, "gyrA_wt": gyrA,
                   "blaX": blaX, "decoy": decoy,
                   "parC_resistant_allele": parC_mut}, fh)
    print(f"fixture: {a.n_samples} genomes, {n_res} resistant, "
          f"{len(core) + 5} distinct genes -> {a.out}")

if __name__ == "__main__":
    main()
