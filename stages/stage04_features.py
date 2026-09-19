#!/usr/bin/env python3
"""Stage 04 — CDS sequence -> 256-d node feature.

Outputs
  work/node_vectors.json   {cds_id: [256 floats]}   (model input)
  work/vectorizer.joblib   fitted IDF + projection; embeds an unseen isolate
                           on identical axes, which is what makes the trained
                           model applicable outside this cohort.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amrchannel.features import FeatureConfig, fit_vectoriser


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--n-components", type=int, default=256)
    ap.add_argument("--min-df", type=int, default=1,
                    help="a k-mer must appear in this many distinct NODES. "
                         "Raising it prunes singletons; check --min-df against "
                         "your known determinants before trusting a high value.")
    ap.add_argument("--max-df-frac", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    with open(os.path.join(a.work_dir, "sequences.json")) as fh:
        seqs = json.load(fh)
    print(f"stage 04: vectorising {len(seqs):,} unique CDS")
    cfg = FeatureConfig(n_components=a.n_components, min_df=a.min_df,
                        max_df_frac=a.max_df_frac, seed=a.seed)
    vec, vectors = fit_vectoriser(seqs, cfg)

    out = os.path.join(a.work_dir, "node_vectors.json")
    with open(out, "w") as fh:
        json.dump({k: v.tolist() for k, v in vectors.items()}, fh)
    vec.save(os.path.join(a.work_dir, "vectorizer.joblib"))
    with open(os.path.join(a.work_dir, "stage04_summary.json"), "w") as fh:
        json.dump({"n_vectors": len(vectors), "dim": a.n_components,
                   "min_df": a.min_df, "max_df_frac": a.max_df_frac,
                   "seed": a.seed}, fh, indent=1)
    print(f"  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
