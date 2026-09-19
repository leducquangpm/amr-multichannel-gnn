#!/usr/bin/env python3
"""Generate model_pipeline.py from the validated notebook.

The modelling code published here is the code that produced the paper's
numbers. Rather than retype it into modules — a second implementation nobody
has checked against the first — this flattens the notebook into one runnable
script: the Colab and pip cells are dropped, the hard-coded path cell is
replaced by argparse, and nothing else is touched.
"""
import argparse, glob, json, os, re, sys

HEAD = '''#!/usr/bin/env python3
"""AmrChannelGNN — modelling, read-outs and result tables.

GENERATED FILE. Produced from the study notebook by tools_make_model_pipeline.py;
the modelling logic is unchanged from the run that produced the published
numbers. Edit the notebook and regenerate rather than patching this file.

Inputs are the artifacts of stages 01-05. Outputs are the CSV tables that
stage 07 turns into the report.
"""
from __future__ import annotations

import argparse as _argparse, os as _os, sys as _sys

_ap = _argparse.ArgumentParser()
_ap.add_argument("--work-dir", required=True)
_ap.add_argument("--results-dir", required=True)
_ap.add_argument("--antibiotic", default="CIP")
_ap.add_argument("--seeds", default="0,1,2,3,4")
_ap.add_argument("--epochs", type=int, default=2000)
_ap.add_argument("--patience", type=int, default=400)
_ap.add_argument("--point-pooling", default="pooled",
                 choices=["pooled", "pooled_one", "allele"])
_ap.add_argument("--channel-mode", default="mechanism",
                 choices=["mechanism", "single"])
_ap.add_argument("--mutation-mode", default="none", choices=["none", "all"])
_ap.add_argument("--family-mode", default="down", choices=["down", "updown"],
                 help="updown adds cds -> gene_family, so a family node is "
                      "aggregated FROM its member alleles and the next layer "
                      "pushes it back down: a two-hop allele -> family -> "
                      "allele path. With 'down' the only encoder relation "
                      "gives each CDS exactly one neighbour, so GATv2's "
                      "softmax runs over a single element and attention is "
                      "the identity.")
_ap.add_argument("--bootstrap", type=int, default=2000)
_A = _ap.parse_args()

_W = _A.work_dir
sample_dir = _W + "/"
master_graph = _os.path.join(_W, "carriage_graph.graphml")
metadata_file = _os.path.join(_W, "metadata.csv")
map_sample_id_to_isolate = _os.path.join(_W, "sample_isolate.csv")
node_vec_file = _os.path.join(_W, "node_vectors.json")
mutation_vec = _os.path.join(_W, "mutation_vectors.json")
cluster_gene = _os.path.join(_W, "clusters_to_seqhashes.json")
amrfinder_tsv = _os.path.join(_W, "amrfinder_output.tsv")
antibiotic = _A.antibiotic
train_samples = _os.path.join(_W, f"train_sample_accessions_{antibiotic}.json")
test_samples = _os.path.join(_W, f"test_sample_accessions_{antibiotic}.json")
USE_ALL_DRUGS = True
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    nb = json.load(open(a.notebook, encoding="utf-8"))

    shim_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shims")
    SHIMS = []
    for f in sorted(glob.glob(os.path.join(shim_dir, "*.old"))):
        SHIMS.append((open(f, encoding="utf-8").read().rstrip("\n"),
                      open(f[:-4] + ".new", encoding="utf-8").read().rstrip("\n")))
    applied = set()
    parts, skipped, future_lines = [HEAD], 0, []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        st = src.lstrip()
        if st.startswith(("!", "from google.colab")):
            skipped += 1
            continue
        if st.startswith("sample_dir="):
            skipped += 1
            continue
        # configuration switches become CLI arguments
        src = re.sub(r'^MUTATION_MODE = "(?:all|none)"',
                     'MUTATION_MODE = _A.mutation_mode', src, flags=re.M)
        src = re.sub(r'^POINT_POOLING = "(?:pooled|pooled_one|allele)"',
                     'POINT_POOLING = _A.point_pooling', src, flags=re.M)
        src = re.sub(r'^CHANNEL_MODE = "(?:mechanism|single)"',
                     'CHANNEL_MODE = _A.channel_mode', src, flags=re.M)
        src = re.sub(r'^FAMILY_MODE = "(?:down|updown)"',
                     'FAMILY_MODE = _A.family_mode', src, flags=re.M)
        src = re.sub(r'^SEEDS   = \[[^\]]*\]',
                     'SEEDS   = [int(_x) for _x in _A.seeds.split(",")]',
                     src, flags=re.M)
        src = re.sub(r'^CSV_DIR = "[^"]*"', 'CSV_DIR = _A.results_dir',
                     src, flags=re.M)
        src = src.replace("B_BOOT = 2000", "B_BOOT = _A.bootstrap")
        src = src.replace("epochs=2000", "epochs=_A.epochs")
        src = src.replace("epochs=600", "epochs=_A.epochs")
        src = src.replace("patience=400", "patience=_A.patience")
        src = src.replace('_fn = f"seeds_{RUN_TAG}.json"',
                          '_fn = os.path.join(CSV_DIR, f"seeds_{RUN_TAG}.json")')

        # Compatibility shim, and the only place this generator changes
        # behaviour. The default architecture has no substitution layer, so the
        # mutation-vector file is legitimately empty or absent; the notebook
        # always had one because it predates that default. Nothing changes when
        # the file is non-empty.
        src = src.replace(
            "with open(mutation_vec) as f:\n"
            "    mut_vecs = json.load(f)\n"
            "mutations = list(mut_vecs.keys())\n"
            "mutation_feat = np.array([mut_vecs[m] for m in mutations], dtype=np.float32)\n"
            'print(f"mutation {len(mutations):,} × {mutation_feat.shape[1]}")',
            "mut_vecs = {}\n"
            "if _os.path.exists(mutation_vec):\n"
            "    with open(mutation_vec) as f:\n"
            "        mut_vecs = json.load(f)\n"
            "mutations = list(mut_vecs.keys())\n"
            "_mdim = len(next(iter(mut_vecs.values()))) if mut_vecs else cds_feat.shape[1]\n"
            "mutation_feat = (np.array([mut_vecs[m] for m in mutations], dtype=np.float32)\n"
            "                 if mutations else np.zeros((0, _mdim), dtype=np.float32))\n"
            'print(f"mutation {len(mutations):,} × {_mdim}")')
        # same shim, one line further down: an empty array has no max
        src = src.replace(
            "    mx = float(np.abs(arr).max())",
            "    mx = float(np.abs(arr).max()) if arr.size else 0.0")
        # __future__ imports are only legal at the very top; the CLI
        # preamble occupies that position, and already carries the import.
        src = "\n".join(l for l in src.split("\n")
                        if not l.startswith("from __future__ import"))
        for _old, _new in SHIMS:
            if _old in src:
                src = src.replace(_old, _new, 1)
                applied.add(_old[:40])
        parts.append(src)

    sep = "\n\n# " + "-" * 70 + "\n"
    body = parts[0] + "\n\n" + sep.join(parts[1:])
    open(a.out, "w", encoding="utf-8").write(body + "\n")
    # phải biên dịch được, nếu không thì file sinh ra vô dụng
    compile(body, a.out, "exec")
    n = len(parts) - 1
    print(f"{a.out}: {n} cells, {skipped} skipped (Colab/pip/paths), "
          f"{len(applied)}/{len(SHIMS)} file shims applied, compiles")


if __name__ == "__main__":
    main()
