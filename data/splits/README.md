# Train / test lists of the paper

These are the two lists the published numbers were measured on: the
study notebook read them as `train_sample_accessions_CIP.json` and
`test_sample_accessions_CIP.json`. One split is shared by all eleven drugs;
`CIP` in the file names is only the key the lists were stored under.

| file | isolates | role |
|---|---|---|
| `train_sample_accessions_CIP.json` | 1,321 | training **pool** (training + validation) |
| `test_sample_accessions_CIP.json` | 331 | held-out test set |

The two lists do not overlap. Together they cover 1,652 of the 1,653 isolates;
the remaining isolate is in neither list (an upstream accession-list mismatch,
reported in the paper) and stays unassigned.

The validation set is not a file. The modelling stage carves it out of the
pool separately for every seed, by sequence type (one fifth of the pool's STs,
entire), so training and validation never share an ST. The test set is fixed
with the cohort and is **not** ST-disjoint from training; the paper reports
the margin over a kNN lineage floor measured on the same split for that
reason.

Use both lists when reproducing the paper:

```yaml
split:
  train_list: data/splits/train_sample_accessions_CIP.json
  test_list:  data/splits/test_sample_accessions_CIP.json
```

Without them, stage 05 draws a new test set by whole sequence types, which is
ST-disjoint and therefore a different (stricter) evaluation than the paper's.
