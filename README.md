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
| 05 | `stages/stage05_assemble.py` | all of the above + metadata | graph, metadata, splits |
| 06 | `model_pipeline.py` | stage 05 artifacts | ~23 result tables per arm |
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
accuracy, which is what makes this failure worth naming.

---

## Reading the report

`results/report.md` has eight sections. Three of them are there to stop the
others being over-read:

- **§3 "Is the lineage floor a disguised resistome model?"** re-runs the
  nearest-neighbour baseline with the annotated resistome deleted. If the floor
  does not move, the baseline is a lineage matcher and the model's margin is
  measured against lineage. If it drops, quote the margin over the
  resistome-free floor.
- **§6 replicate floor** repeats one configuration unchanged. Any difference
  smaller than that spread is re-running the same model, not a finding. The
  report also prints the p-value floor: with five seeds an exact sign-flip test
  cannot go below `2/2^5 = 0.0625` however clean the split.
- **§7 co-occurrence ceiling** lists determinant pairs whose carrier sets are
  nested. Inside such a block no attribution method separates the members from
  observational data; a ranking there is one entry, not a winner.

Paired comparisons are computed from per-seed values, never from arm means, and
every number carries the run it came from. All arms in one report must share a
seed list — the report checks and says so if they do not.

---

## Reproducing the study

The published numbers come from seven runs that differ in one switch each. They
are the `arms:` block in `config.example.yaml`: three identical replicates of
the default (which give the replicate floor), the two representation arms, the
single-channel ablation, and the `family_updown` arm that adds the
`cds → family → cds` message path. Use the same seed list for all seven.

`model_pipeline.py` is a **generated file**: `tools_make_model_pipeline.py`
flattens the study notebook into one script, so the modelling code published
here is the code that produced the published numbers rather than a
reimplementation. It applies exactly three documented changes, all of them
making the study code tolerate inputs the study did not have:

1. the hard-coded Colab paths become command-line arguments;
2. an empty or absent mutation-vector file is accepted (the default
   architecture has no substitution layer, which postdates the notebook);
3. a graph node may declare its kind, so sample identifiers need not be ENA
   accessions — see `shims/01_node_kind.{old,new}`.

Regenerate with:

```bash
python tools_make_model_pipeline.py --notebook AmrChannelGNN.ipynb \
                                    --out model_pipeline.py
```

---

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
  training, which removes the leak that decides when training stops. That is
  not the same as a lineage-held-out test set, and the report does not claim it
  is.
- **It does not settle "mechanism or clonal background?"** It makes the question
  measurable on one cohort. The two principal read-outs are uncorrelated across
  drugs, which is why the report prints both and refuses to combine them into a
  score.

## Layout

```
amrchannel/       library: seqhash, GFF parsing, features, PanTA reader and
                  clustering fallbacks, annotation checks, splits, graph writing
stages/           one script per stage, each runnable on its own
shims/            the three documented edits applied to the study notebook
tests/            synthetic fixture, AMRFinderPlus and PanTA stubs, end-to-end
                  test
model_pipeline.py generated; modelling, read-outs, result tables
run_all.py        config-driven orchestration
```
