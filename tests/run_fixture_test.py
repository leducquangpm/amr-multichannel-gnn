#!/usr/bin/env python3
"""End-to-end test on a synthetic cohort. No external tools, no real data.

Proves the chain runs and that the artifacts each stage promises actually
appear. It does NOT prove the science: the fixture is 40 toy genomes and the
annotation comes from a stub that knows the planted answer. A green run here
means the plumbing is intact, nothing more.
"""
import json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FX = os.path.join(ROOT, ".fixture")
PY = sys.executable


def run(cmd, **kw):
    print("\n$ " + " ".join(str(c) for c in cmd))
    rc = subprocess.call([str(c) for c in cmd], **kw)
    if rc != 0:
        sys.exit(f"FAILED (exit {rc}): {' '.join(str(c) for c in cmd)}")


def expect(path, what):
    if not os.path.exists(path):
        sys.exit(f"FAILED: {what} did not produce {path}")
    return path


def main():
    shutil.rmtree(FX, ignore_errors=True)
    data, work, res = (os.path.join(FX, d) for d in ("data", "work", "results"))
    os.makedirs(FX, exist_ok=True)

    run([PY, os.path.join(HERE, "make_fixture.py"), "--out", data])
    run([PY, os.path.join(ROOT, "stages", "stage01_parse_gff.py"),
         "--gff-dir", os.path.join(data, "gff"), "--out-dir", work])
    for f in ("proteins.faa", "sequences.json", "sample_cds.tsv",
              "locus_map.tsv"):
        expect(os.path.join(work, f), "stage 01")

    # The no-dependency fallback still has to work.
    run([PY, os.path.join(ROOT, "stages", "stage02_cluster_families.py"),
         "--work-dir", work, "--backend", "gene_name"])
    expect(os.path.join(work, "clusters_to_seqhashes.json"), "stage 02")

    # The study's path: read clusters PanTA already inferred. What is tested
    # here is the join — PanTA names members by locus tag, nodes here are
    # hashes — not PanTA itself, which the stub stands in for.
    panta = os.path.join(FX, "panta")
    run([PY, os.path.join(HERE, "fake_panta.py"),
         "--gff-dir", os.path.join(data, "gff"), "--out-dir", panta])
    run([PY, os.path.join(ROOT, "stages", "stage02_cluster_families.py"),
         "--work-dir", work, "--backend", "panta", "--panta-dir", panta])
    expect(os.path.join(work, "clusters_to_seqhashes.json"), "stage 02")
    s2 = json.load(open(os.path.join(work, "stage02_summary.json")))
    if s2.get("backend") != "panta":
        sys.exit(f"FAILED: stage 02 summary says backend={s2.get('backend')!r}")
    if s2.get("member_match_fraction", 0) < 0.90:
        sys.exit(f"FAILED: only {s2.get('member_match_fraction')} of PanTA "
                 f"cluster members joined to a CDS node. The locus-tag bridge "
                 f"is broken, which on real data would give every CDS its own "
                 f"family without any error.")
    if s2.get("n_nodes_multi_cluster", 0):
        sys.exit(f"FAILED: {s2['n_nodes_multi_cluster']} node(s) were claimed "
                 f"by two clusters on a fixture where gene names are unique — "
                 f"the paralog cell was split instead of counted once.")
    fams = json.load(open(os.path.join(work, "clusters_to_seqhashes.json")))
    if not any(f.startswith("core") for f in fams):
        sys.exit("FAILED: PanTA cluster names did not survive into the family "
                 f"ids (got e.g. {sorted(fams)[:3]})")

    run([PY, os.path.join(HERE, "fake_amrfinder.py"),
         "--work-dir", work, "--fixture", data])
    run([PY, os.path.join(ROOT, "stages", "stage03_annotate_amr.py"),
         "--work-dir", work,
         "--existing", os.path.join(work, "amrfinder_output.tsv")])

    run([PY, os.path.join(ROOT, "stages", "stage04_features.py"),
         "--work-dir", work])
    expect(os.path.join(work, "node_vectors.json"), "stage 04")
    expect(os.path.join(work, "vectorizer.joblib"), "stage 04")

    run([PY, os.path.join(ROOT, "stages", "stage05_assemble.py"),
         "--work-dir", work, "--metadata", os.path.join(data, "metadata.csv"),
         "--min-obs", 10])
    expect(os.path.join(work, "carriage_graph.graphml"), "stage 05")

    arm = os.path.join(res, "default")
    run([PY, os.path.join(ROOT, "model_pipeline.py"), "--work-dir", work,
         "--results-dir", arm, "--seeds", "0,1", "--epochs", 30,
         "--patience", 10, "--bootstrap", 100])
    n_csv = len([f for f in os.listdir(arm) if f.endswith(".csv")])
    if n_csv < 10:
        sys.exit(f"FAILED: modelling stage wrote only {n_csv} tables")
    # The planted determinants must reach the graph as pseudo-alleles: two
    # curated substitutions (POINT::) and one lost porin (::absent). Zero here
    # means the annotation was read but not understood — e.g. AMRFinderPlus
    # 4.x column names — and every mechanism read-out would measure nothing.
    import csv, glob
    pn = glob.glob(os.path.join(arm, "t3_pseudo_nodes_*.csv"))
    row = next(csv.DictReader(open(pn[0], encoding="utf-8-sig"))) if pn else {}
    if int(row.get("n_point_nodes") or 0) < 2:
        sys.exit(f"FAILED: expected 2 POINT:: nodes, got "
                 f"{row.get('n_point_nodes')}")
    if int(row.get("n_absent_nodes") or 0) < 1:
        sys.exit(f"FAILED: expected an ompC::absent node, got "
                 f"{row.get('n_absent_nodes')}")
    if not glob.glob(os.path.join(arm, "t6c_baseline_gbm_perdrug_*.csv")):
        sys.exit("FAILED: the GBM baseline table t6c was not written")

    run([PY, os.path.join(ROOT, "stages", "stage07_report.py"),
         "--results", arm, "--out", os.path.join(res, "report.md")])
    rep = expect(os.path.join(res, "report.md"), "stage 07")
    body = open(rep, encoding="utf-8").read()
    for needed in ("What was run", "Cohort and graph", "Files behind"):
        if needed not in body:
            sys.exit(f"FAILED: report is missing the section {needed!r}")

    print(f"\nPASS — {n_csv} result tables and a report from 40 synthetic "
          f"genomes.\n  {rep}")
    print("  (plumbing only: the fixture's annotation is a stub)")


if __name__ == "__main__":
    main()
