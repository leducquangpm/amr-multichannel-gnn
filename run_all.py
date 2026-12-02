#!/usr/bin/env python3
"""Run the whole pipeline from a config file.

    python run_all.py --config config.yaml
    python run_all.py --config config.yaml --from 4 --to 7
    python run_all.py --config config.yaml --dry-run

Stages are idempotent and write into work_dir; re-running from a later stage
reuses what is already there. Each stage prints what it did and writes a
stageNN_summary.json, so a finished work_dir explains itself.
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["01_parse_gff", "02_cluster_families", "03_annotate_amr",
          "04_features", "05_assemble", "06_model", "07_report"]


def load_config(path):
    text = open(path, encoding="utf-8").read()
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            sys.exit("PyYAML is not installed and the config is not JSON. "
                     "pip install pyyaml, or write the config as JSON.")


def build_commands(c):
    work, res = c["work_dir"], c["results_dir"]
    py = sys.executable
    S = lambda n: os.path.join(HERE, "stages", f"stage{n}.py")
    g = c.get("gff", {}); cl = c.get("cluster", {}); an = c.get("annotate", {})
    fe = c.get("features", {}); sp = c.get("split", {}); mo = c.get("model", {})
    cmds = {
        "01_parse_gff": [py, S("01_parse_gff"), "--gff-dir", c["gff_dir"],
                         "--out-dir", work,
                         "--table", str(g.get("translation_table", 11)),
                         "--min-aa", str(g.get("min_aa", 20))],
        "02_cluster_families": [py, S("02_cluster_families"), "--work-dir", work,
                                "--backend", cl.get("backend", "auto"),
                                "--identity", str(cl.get("identity", 0.70)),
                                "--min-seq-id", str(cl.get("min_seq_id", 0.90)),
                                "--coverage", str(cl.get("coverage", 0.80)),
                                "--threads", str(c.get("threads", 8))],
        "03_annotate_amr": [py, S("03_annotate_amr"), "--work-dir", work,
                            "--threads", str(c.get("threads", 8))],
        "04_features": [py, S("04_features"), "--work-dir", work,
                        "--n-components", str(fe.get("n_components", 256)),
                        "--min-df", str(fe.get("min_df", 1)),
                        "--max-df-frac", str(fe.get("max_df_frac", 0.99)),
                        "--seed", str(fe.get("seed", 0))],
        "05_assemble": [py, S("05_assemble"), "--work-dir", work,
                        "--metadata", c["metadata"],
                        "--sample-col", c.get("sample_col", "sample"),
                        "--st-col", c.get("st_col", "ST"),
                        "--antibiotic", c.get("antibiotic", "CIP"),
                        "--test-frac", str(sp.get("test_frac", 0.20)),
                        "--seed", str(sp.get("seed", 0))],
    }
    if cl.get("panta_dir"):
        cmds["02_cluster_families"] += ["--panta-dir", cl["panta_dir"]]
    if cl.get("run_panta"):
        cmds["02_cluster_families"] += ["--run-panta",
                                        "--gff-dir", c["gff_dir"]]
    if an.get("organism"):
        cmds["03_annotate_amr"] += ["--organism", an["organism"]]
    if an.get("existing_tsv"):
        cmds["03_annotate_amr"] += ["--existing", an["existing_tsv"]]
    if sp.get("test_list"):
        cmds["05_assemble"] += ["--test-list", sp["test_list"]]
    if sp.get("train_list"):
        cmds["05_assemble"] += ["--train-list", sp["train_list"]]

    arms = c.get("arms") or [{"name": "default"}]
    for arm in arms:
        extra = set(arm) - {"name", "channel_mode", "family_mode"}
        if extra:
            sys.exit(f"arm {arm.get('name')!r}: unknown key(s) {sorted(extra)}. "
                     f"An arm sets only channel_mode and family_mode; the "
                     f"point_pooling and mutation_mode options were removed.")
    cmds["06_model"] = []
    for arm in arms:
        out = os.path.join(res, arm["name"])
        cmds["06_model"].append(
            [py, os.path.join(HERE, "model_pipeline.py"),
             "--work-dir", work, "--results-dir", out,
             "--antibiotic", c.get("antibiotic", "CIP"),
             "--seeds", ",".join(str(s) for s in mo.get("seeds", [0, 1, 2, 3, 4])),
             "--epochs", str(mo.get("epochs", 2000)),
             "--patience", str(mo.get("patience", 400)),
             "--bootstrap", str(mo.get("bootstrap", 2000)),
             "--channel-mode", arm.get("channel_mode", "mechanism"),
             "--family-mode", arm.get("family_mode", "down")]
            + (["--rules", c["rules"]] if c.get("rules") else []))
    cmds["07_report"] = [py, S("07_report"), "--out",
                         os.path.join(res, "report.md"), "--results"] + \
        [os.path.join(res, a["name"]) for a in arms]
    return cmds


def main():
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--to", dest="end", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    c = load_config(a.config)
    os.makedirs(c["work_dir"], exist_ok=True)
    os.makedirs(c["results_dir"], exist_ok=True)
    cmds = build_commands(c)

    for i, name in enumerate(STAGES, 1):
        if i < a.start or i > a.end:
            continue
        group = cmds[name]
        group = group if isinstance(group[0], list) else [group]
        for cmd in group:
            print(f"\n=== stage {i:02d} {name} " + "=" * 40)
            print("  " + " ".join(cmd))
            if a.dry_run:
                continue
            t0 = time.time()
            rc = subprocess.call(cmd)
            if rc != 0:
                print(f"\n!! stage {i:02d} {name} exited {rc}. Nothing after "
                      f"this point was run.")
                return rc
            print(f"  stage {i:02d} done in {time.time() - t0:.0f}s")
    print(f"\nreport: {os.path.join(c['results_dir'], 'report.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
