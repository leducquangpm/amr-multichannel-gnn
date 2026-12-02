#!/usr/bin/env python3
"""Stage 05 — assemble the model inputs: graph, metadata, splits.

Takes your metadata file in whatever shape it has and writes the three things
the modelling stage reads:

  work/carriage_graph.graphml   sample nodes, CDS nodes, carriage edges
  work/metadata.csv             Isolate, ST, one column per drug (S/I/R)
  work/sample_isolate.csv       isolate -> sample_accession
  work/{train,test}_sample_accessions_<AB>.json   (train = training POOL;
                                the modelling stage carves validation from
                                it per seed, by sequence type)

Drug columns are detected the same way the modelling code detects them: a
column is a drug if every non-empty value is one of S, I, R. That rule is
stated here rather than hidden, because a phenotype column encoded 0/1 or
susceptible/resistant will be silently skipped and the drug will simply not
appear in the results.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amrchannel.graphml import write_carriage_graphml   # noqa: E402
from amrchannel.splits import pool_and_test, read_split_file  # noqa: E402

VALID = {"S", "I", "R"}


def detect_drug_columns(rows: list, exclude: set, min_obs: int = 30) -> list:
    if not rows:
        return []
    drugs = []
    for col in rows[0]:
        if col in exclude:
            continue
        vals = [(r.get(col) or "").strip() for r in rows]
        seen = {v for v in vals if v}
        if seen and seen <= VALID and sum(1 for v in vals if v) >= min_obs:
            drugs.append(col)
    return drugs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--metadata", required=True, help="your metadata CSV")
    ap.add_argument("--sample-col", default="sample")
    ap.add_argument("--st-col", default="ST")
    ap.add_argument("--antibiotic", default="CIP")
    ap.add_argument("--min-obs", type=int, default=30,
                    help="a drug column needs this many observed phenotypes")
    ap.add_argument("--test-list", default=None,
                    help="JSON list of held-out sample ids; strongly preferred "
                         "over letting the split be redrawn. The study's list "
                         "is data/splits/test_sample_accessions_CIP.json")
    ap.add_argument("--train-list", default=None,
                    help="JSON list of the training POOL (train + validation). "
                         "With --test-list, both are used verbatim. The "
                         "study's list is "
                         "data/splits/train_sample_accessions_CIP.json")
    ap.add_argument("--test-frac", type=float, default=0.20,
                    help="only when no --test-list is given")
    ap.add_argument("--seed", type=int, default=0,
                    help="only when no --test-list is given")
    a = ap.parse_args(argv)

    with open(a.metadata, newline="", encoding="utf-8-sig") as fh:
        meta = list(csv.DictReader(fh))
    if not meta:
        print(f"!! {a.metadata} is empty")
        return 2
    if a.sample_col not in meta[0]:
        print(f"!! no column {a.sample_col!r} in {a.metadata}; "
              f"columns are {sorted(meta[0])[:10]}")
        return 2

    carriage, samples_seen, cds_seen = [], set(), set()
    with open(os.path.join(a.work_dir, "sample_cds.tsv")) as fh:
        next(fh, None)
        for line in fh:
            s, c, n = line.rstrip("\n").split("\t")
            carriage.append((s, c, float(n)))
            samples_seen.add(s)
            cds_seen.add(c)

    meta_ids = {(r.get(a.sample_col) or "").strip() for r in meta}
    keep = sorted(samples_seen & meta_ids)
    only_graph = sorted(samples_seen - meta_ids)
    only_meta = sorted(meta_ids - samples_seen)
    print(f"stage 05: {len(samples_seen)} genomes, {len(meta_ids)} metadata "
          f"rows, {len(keep)} matched")
    if only_graph:
        print(f"  ! {len(only_graph)} genome(s) have no metadata row and are "
              f"dropped, e.g. {only_graph[:3]}")
    if only_meta:
        print(f"  ! {len(only_meta)} metadata row(s) have no genome, e.g. "
              f"{only_meta[:3]}")
    if not keep:
        print("  !! no sample id matched. --sample-col must name the column "
              "holding the SAME identifier as the GFF file stems.")
        return 2

    st_of = {}
    for r in meta:
        sid = (r.get(a.sample_col) or "").strip()
        if sid in set(keep):
            st_of[sid] = (r.get(a.st_col) or "unknown").strip() or "unknown"
    n_st = len(set(st_of.values()))
    print(f"  {n_st} sequence types")
    if n_st < 2:
        print("  ! one sequence type for the whole cohort: the lineage "
              "baselines and the ST-disjoint validation split become vacuous.")

    drugs = detect_drug_columns(meta, exclude={a.sample_col, a.st_col},
                                min_obs=min(a.min_obs, len(keep)))
    if not drugs:
        print(f"  !! no drug column found. A column qualifies when every "
              f"non-empty value is one of S/I/R and at least "
              f"{min(a.min_obs, len(keep))} are observed.")
        return 2
    print(f"  {len(drugs)} drug column(s): {', '.join(drugs)}")
    if a.antibiotic not in drugs:
        print(f"  ! --antibiotic {a.antibiotic} is not among them; the focus "
              f"drug of the concentration read-out will fall back to whichever "
              f"drug carries the most curated nodes.")

    os.makedirs(a.work_dir, exist_ok=True)
    with open(os.path.join(a.work_dir, "metadata.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Isolate", "ST"] + drugs)
        for r in meta:
            sid = (r.get(a.sample_col) or "").strip()
            if sid not in st_of:
                continue
            w.writerow([sid, st_of[sid]] +
                       [(r.get(d) or "").strip() for d in drugs])
    with open(os.path.join(a.work_dir, "sample_isolate.csv"), "w",
              newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["isolate", "sample_accession"])
        for sid in keep:
            w.writerow([sid, sid])

    # The default architecture has no substitution layer, but the loader
    # still opens this file. An empty map is the honest way to say "no
    # mutation nodes" — deleting the read would be a change to modelling code
    # that has not been re-validated.
    with open(os.path.join(a.work_dir, "mutation_vectors.json"), "w") as fh:
        json.dump({}, fh)

    keep_set = set(keep)
    write_carriage_graphml(
        os.path.join(a.work_dir, "carriage_graph.graphml"),
        keep, sorted(cds_seen),
        ((s, c, n) for s, c, n in carriage if s in keep_set))

    splits = pool_and_test(
        keep, st_of, test_frac=a.test_frac, seed=a.seed,
        train_list=read_split_file(a.train_list) if a.train_list else None,
        test_list=read_split_file(a.test_list) if a.test_list else None)
    for name in ("train", "test"):
        p = os.path.join(a.work_dir,
                         f"{name}_sample_accessions_{a.antibiotic}.json")
        with open(p, "w") as fh:
            json.dump(sorted(splits[name]), fh, indent=1)
    # a stale validation list from an older version of this stage would be
    # misleading: the modelling stage never read it
    _stale = os.path.join(a.work_dir, f"val_sample_accessions_{a.antibiotic}.json")
    if os.path.exists(_stale):
        os.remove(_stale)

    with open(os.path.join(a.work_dir, "stage05_summary.json"), "w") as fh:
        json.dump({"n_samples": len(keep), "n_ST": n_st, "drugs": drugs,
                   "n_cds_nodes": len(cds_seen),
                   "n_carriage_edges": sum(1 for s, _, _ in carriage
                                           if s in keep_set),
                   "n_train_pool": len(splits["train"]),
                   "n_test": len(splits["test"]),
                   "n_unassigned": len(splits["unassigned"]),
                   "test_list_supplied": bool(a.test_list),
                   "train_list_supplied": bool(a.train_list),
                   "dropped_no_metadata": len(only_graph)}, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
