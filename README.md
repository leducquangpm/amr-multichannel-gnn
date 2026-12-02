# AmrChannelGNN

Mechanism-channel graph neural network for antimicrobial-resistance prediction,
with a pre-deployment audit that asks whether the model learned resistance
mechanisms or clonal background.

**In:** annotated genomes (GFF3) and a metadata table.
**Out:** a results report with the paper's tables, plus every table as CSV.

```bash
pip install -r requirements.txt
cp config.example.yaml config.yaml    # edit the paths
python run_all.py --config config.yaml
# -> results/report.md
```

Check the plumbing first, on a synthetic cohort, with nothing installed beyond
the Python requirements:

```bash
make test      # ~2 minutes, 40 toy genomes, no external tools, no real data
```

---

## What the pipeline does

| Stage | Script | In | Out |
|---|---|---|---|
| 01 | `stages/stage01_parse_gff.py` | GFF3 (+ genome FASTA) | `proteins.faa`, `sequences.json`, `sample_cds.tsv`, `locus_map.tsv` |
| 02 | `stages/stage02_cluster_families.py` | PanTA output + `locus_map.tsv` | `clusters_to_seqhashes.json` |
| 03 | `stages/stage03_annotate_amr.py` | `proteins.faa` | `amrfinder_output.tsv` |
| 04 | `stages/stage04_features.py` | `sequences.json` | `node_vectors.json`, `vectorizer.joblib` |
| 05 | `stages/stage05_assemble.py` | all of the above + metadata | graph, metadata, training pool and test list |
| 06 | `model_pipeline.py` | stage 05 artifacts + `rules/channel_rules.csv` | ~25 result tables per arm |
| 07 | `stages/stage07_report.py` | result tables | `report.md`, `report_tables/` |

Stages are idempotent and write a `stageNN_summary.json`, so a finished
`work/` explains itself. `python run_all.py --config config.yaml --from 4`
resumes rather than restarts.

### The identifier contract

A CDS node id is the hash of its protein sequence, **and the same string is the
FASTA header handed to AMRFinderPlus**, so the annotator's `Protein id` comes
back as a node id and the join is an identity. There is no mapping table
between an annotation and a graph node, because every such table is a chance to
attach a resistance call to the wrong allele without anyone noticing. Stage 03
verifies the join and refuses to continue if it is empty.

One consequence: re-running from GFF produces a **new, self-consistent** id
space. It does not reproduce ids from another project.

### Gene families come from PanTA

The study's pan-genome is inferred by **PanTA** [1], run on the same GFF files
stage 01 reads. Stage 02 does not re-cluster anything; it reads PanTA's
Roary-style `gene_presence_absence.csv`:

```yaml
cluster:
  backend: panta
  panta_dir: /path/to/panta_output    # PanTA's -o (or -c for `panta add`)
```

```bash
# how that directory is produced, outside this pipeline
panta main -g data/gff/*.gff -o panta_output -t 16
```

**The join is the part that can quietly go wrong.** PanTA names cluster members
by *locus tag* — a feature in one genome. Nodes here are *dereplicated
sequences* named by hash, one node standing for every isolate that carries the
byte-identical protein. Stage 01 therefore writes `locus_map.tsv`, registering
both the GFF `locus_tag` and `ID` attributes (which one a pan-genome tool echoes
back is not guaranteed), and stage 02 **reports the match rate** instead of
assuming it: it aborts if nothing joins and warns below 90 %. A silent join
failure would give every CDS its own family, which looks like a very open
pan-genome and is invisible in every downstream number.

Two conflicts are resolved explicitly rather than by file order, and both are
counted in `stage02_summary.json`:

- a node claimed by several clusters (PanTA splits paralogs; this pipeline
  dereplicates identical proteins) goes to the majority of its locus tags, ties
  broken on the cluster name;
- a locus tag with no node (stage 01 drops CDS below `gff.min_aa`, PanTA does
  not) is skipped and counted.

`--run-panta` will invoke `panta main` from here, but that is for small test
sets: a real cohort takes hours and belongs in a job script.

Two fallbacks exist for people without PanTA output. **Neither reproduces the
study's families**, and `stage02_summary.json` always records which backend
ran. `mmseqs` clusters the proteins by sequence identity; `gene_name` groups by
the GFF `gene=` attribute and is much weaker still, because every unnamed CDS
becomes its own family.

[1] Le, Nguyen et al. *PanTA: ultra-fast gene-centred pangenome construction
for very large collections of genomes.* <https://github.com/amromics/panta> ·
<https://pmc.ncbi.nlm.nih.gov/articles/PMC11304767/>

### External tools

Stage 03 wraps a tool that is not pip-installable (and stage 02 needs PanTA, or
MMseqs2 for the fallback):

```bash
conda install -c bioconda ncbi-amrfinderplus mmseqs2
amrfinder -u          # download the AMRFinderPlus database
```

**AMRFinderPlus** (stage 03) supplies the curated catalogue the mechanism
channels are indexed by. **Set `annotate.organism`**: without it AMRFinderPlus
reports acquired genes only, so the target-alteration channel stays empty and
no `POINT::` nodes exist — the model still trains and still reports an
accuracy, which is what makes this failure worth naming. Both the pre-4.0
column names (`Type`, `Subtype`) and the 4.x names (`Element type`,
`Element subtype`) are read; `make test` fails if the planted point mutations
do not become `POINT::` nodes.

### The channel rule table

`rules/channel_rules.csv` maps a normalised gene name to a mechanism channel,
an evidence mode (presence, mutation, absence, expression, intrinsic) and the
CARD drug classes it acts on. It is the table of the paper (56 rules; the
`group` column is for reading only). The first rule that matches wins, so
narrow rules come before broad ones. The modelling stage reads it at run time
(`--rules`, or `rules:` in the config), validates every row, and records the
file's SHA-256 in `r4_run_config` and the rules themselves in
`r3_channel_rules.csv`. Edit a copy rather than the original if you want to
test another rule set.

### Training pool, validation and test

Stage 05 writes two lists: the training **pool** and the **test** set. The
modelling stage carves the validation set out of the pool for every seed, by
sequence type (one fifth of the pool's STs), so each seed sees a different
validation split and training and validation never share an ST. The paper's
lists are in `data/splits/` and are the default in `config.example.yaml`; see
`data/splits/README.md`.

---

## Reading the report

`results/report.md` has eight sections. Four parts of it are there to stop
the rest being over-read:

- **§3 "Is the lineage floor a disguised resistome model?"** re-runs the
  nearest-neighbour baseline with the annotated resistome deleted. If the floor
  does not move, the baseline is a lineage matcher and the model's margin is
  measured against lineage. If it drops, quote the margin over the
  resistome-free floor.
- **§3 "Flat reference"** is gradient boosting (XGBoost) on the same
  presence/absence matrix, with and without the resistome, tuned and
  thresholded on the same validation split and paired with the model by seed.
  It is a reference, not a floor: it says whether a flat model reaches the same
  accuracy without the typed decomposition.
- **§6 comparison between runs** gives the single-channel ablation and the
  bidirectional encoder against the main model, paired by seed, including the
  rank of the drug-by-channel profile matrix. With five seeds an exact
  sign-flip test cannot go below `2/2^5 = 0.0625` however clean the split, and
  the report prints that floor.
- **§7 co-occurrence ceiling** lists determinant pairs whose carrier sets are
  nested. Inside such a block no attribution method separates the members from
  observational data; a ranking there is one entry, not a winner.

Paired comparisons are computed from per-seed values, never from arm means, and
every number carries the run it came from. All arms in one report must share a
seed list — the report checks and says so if they do not.

---

## Reproducing the study

The paper reports three configurations, the `arms:` block of
`config.example.yaml`, run with the same five seeds:

| arm | switch | what it is in the paper |
|---|---|---|
| `default` | — | the model, all tables and audits |
| `single_channel` | `channel_mode: single` | the ablation with one undifferentiated carriage relation |
| `family_updown` | `family_mode: updown` | the bidirectional encoder option |

Use the paper's training pool and test list (`data/splits/`, already set in
`config.example.yaml`), PanTA families, AMRFinderPlus with
`--organism Escherichia`, and `xgboost` installed. Result files carry the tag
`main`, `main_1ch` or `main_famupdown` (the study's own files are tagged
`none`, after a switch that no longer exists).

### Where `model_pipeline.py` comes from

It is the study notebook
`AmrChannelGNN_run1_default_rep1_v2_gbm_patched.ipynb`, flattened into one
script and then trimmed to what the paper and the talk report; the git history
keeps the untrimmed flattening (`Regenerate model_pipeline.py ...`). Compared with
the notebook:

1. the Colab paths are command-line arguments, and a graph node may declare its
   kind, so sample identifiers need not be ENA accessions;
2. the channel rule table is read from `rules/channel_rules.csv` instead of
   being written in the code (the 56 rules are identical);
3. options and experiments the paper does not report are removed: the
   mutation-node encoder layer, the alternative point-mutation poolings, the
   graph-filter sensitivity switches and the superseded `::absent`
   construction, the background-drop control, the alternative policies for
   intermediate (I) calls, the feature-separability table, the
   explainable-ceiling print-out, and the notebook's cell for comparing two
   runs (stage 07 makes that comparison);
4. the GBM baseline uses XGBoost only, and no longer falls back to GNN numbers
   written into the code when the seed loop has not run;
5. AMRFinderPlus 4.x column names are understood, and `r2_annotation_as_used`
   writes the element symbol rather than a Python tuple.

The model and its training loop (cells 2–3b) are unchanged. On the synthetic
fixture, every table the trimmed script keeps has the same values as the
untrimmed script's; only columns and rows describing removed options are gone.
That check is plumbing, not science: the fixture is 40 toy genomes.

## What this pipeline does not do

- **It does not assemble or annotate genomes.** Input is GFF3 from Prokka,
  Bakta or equivalent, with sequence reachable.
- **It does not build the pan-genome.** PanTA does that, from the same GFF
  files; stage 02 reads its output and joins it to the CDS nodes. The two
  clustering fallbacks are there so the pipeline runs without PanTA, not so it
  reproduces the study without it.
- **It does not call sequence types.** `st_col` comes from your metadata; run
  `mlst` or equivalent separately. With one ST for the whole cohort the lineage
  baselines and the ST-disjoint validation split are both vacuous, and stage 05
  says so.
- **It does not do lineage-held-out evaluation.** Validation is ST-disjoint from
  training, which removes the leak that decides when training stops. The
  paper's test set is not ST-disjoint, so the report gives the margin over a
  lineage floor measured on the same split rather than accuracy alone.
- **It does not settle "mechanism or clonal background?"** It makes the question
  measurable on one cohort. The two principal read-outs are uncorrelated across
  drugs, which is why the report prints both and refuses to combine them into a
  score.

## Layout

```
amrchannel/       library: seqhash, GFF parsing, features, PanTA reader and
                  clustering fallbacks, annotation checks, splits, graph writing
stages/           one script per stage, each runnable on its own
rules/            channel_rules.csv, the channel rule table of the paper
data/splits/      the paper's training pool and test list
tests/            synthetic fixture, AMRFinderPlus and PanTA stubs, end-to-end
                  test
model_pipeline.py modelling, baselines, audits, result tables
run_all.py        config-driven orchestration
```
