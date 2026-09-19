#!/usr/bin/env python3
"""Stage 03 — resistance annotation of the dereplicated protein set.

Runs AMRFinderPlus on work/proteins.faa, or validates an output you already
have. Either way it CHECKS that 'Protein id' joins onto the CDS node ids, and
refuses to continue if it does not: an unnoticed join failure produces empty
mechanism channels and an otherwise normal-looking model.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amrchannel.annotate import run_amrfinder, validate_amrfinder, have_amrfinder


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--organism", default=None,
                    help="e.g. Escherichia — enables point-mutation calls")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--existing", default=None,
                    help="skip the run and validate this TSV instead")
    a = ap.parse_args(argv)

    faa = os.path.join(a.work_dir, "proteins.faa")
    out_tsv = os.path.join(a.work_dir, "amrfinder_output.tsv")
    cds_ids = set()
    with open(faa) as fh:
        for line in fh:
            if line.startswith(">"): cds_ids.add(line[1:].strip().split()[0])

    if a.existing:
        print(f"stage 03: validating {a.existing}")
        src = a.existing
        if os.path.abspath(src) != os.path.abspath(out_tsv):
            import shutil; shutil.copyfile(src, out_tsv)
    else:
        if not have_amrfinder():
            print("!! amrfinder not found. Install it, or pass --existing "
                  "with an output produced from THIS work/proteins.faa.")
            return 4
        if not a.organism:
            print("  ! no --organism: AMRFinderPlus will report acquired genes "
                  "but no point mutations, so the target-alteration channel "
                  "will be empty and POINT:: nodes will not exist.")
        run_amrfinder(faa, out_tsv, organism=a.organism, threads=a.threads)

    summary = validate_amrfinder(out_tsv, cds_ids)
    summary["organism"] = a.organism
    with open(os.path.join(a.work_dir, "stage03_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
