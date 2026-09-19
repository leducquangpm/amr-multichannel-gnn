"""Train / validation / test splits, and the reason validation is split by ST.

The test set is held out once and never consulted again. Validation is carved
out of the training pool **by sequence type**, one fifth of STs entire, so no
clone appears on both sides of the early-stopping decision. A random split
gives better validation numbers and a worse gene table: the model stops when it
has memorised the clones it will be scored on.

Splitting by ST is not the same as lineage-held-out evaluation of the test set,
and this module does not pretend otherwise. It removes one specific leak, the
one that decides when training stops.
"""

from __future__ import annotations

import json
import os
import random

__all__ = ["split_by_st", "write_splits", "read_split_file"]


def split_by_st(samples: list, st_of: dict, test_frac: float = 0.20,
                val_frac_of_train: float = 0.20, seed: int = 0,
                held_out: list | None = None, log=print) -> dict:
    """Return ``{"train": [...], "val": [...], "test": [...]}``.

    ``held_out`` pins an existing test list; pass it whenever one exists, so a
    re-run cannot quietly move isolates across the boundary.
    """
    rng = random.Random(seed)
    samples = list(samples)

    if held_out:
        held = set(held_out)
        unknown = held - set(samples)
        if unknown:
            log(f"  ! {len(unknown)} isolate(s) in the held-out list are not "
                f"in the cohort, e.g. {sorted(unknown)[:3]}")
        test = [s for s in samples if s in held]
        pool = [s for s in samples if s not in held]
        log(f"  test set taken from the supplied list: {len(test)} isolates")
    else:
        by_st = {}
        for s in samples:
            by_st.setdefault(st_of.get(s, "unknown"), []).append(s)
        sts = sorted(by_st)
        rng.shuffle(sts)
        n_target = int(round(test_frac * len(samples)))
        test, taken = [], 0
        for st in sts:
            if taken >= n_target:
                break
            test.extend(by_st[st])
            taken += len(by_st[st])
        test_set = set(test)
        pool = [s for s in samples if s not in test_set]
        log(f"  test set drawn by sequence type: {len(test)} isolates, "
            f"{len({st_of.get(s) for s in test})} STs")

    by_st = {}
    for s in pool:
        by_st.setdefault(st_of.get(s, "unknown"), []).append(s)
    sts = sorted(by_st)
    rng.shuffle(sts)
    n_target = int(round(val_frac_of_train * len(pool)))
    val, taken = [], 0
    for st in sts:
        if taken >= n_target:
            break
        val.extend(by_st[st])
        taken += len(by_st[st])
    val_set = set(val)
    train = [s for s in pool if s not in val_set]

    st_tr = {st_of.get(s) for s in train}
    st_va = {st_of.get(s) for s in val}
    shared = st_tr & st_va
    if shared:
        raise AssertionError(
            f"{len(shared)} sequence type(s) appear in both train and "
            f"validation. The split is not ST-disjoint and early stopping "
            f"would be chosen on memorised clones.")
    log(f"  train {len(train)} · val {len(val)} · test {len(test)}   "
        f"(train/val share no ST)")
    return {"train": train, "val": val, "test": test}


def write_splits(splits: dict, out_dir: str, antibiotic: str = "ALL") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name in ("train", "test"):
        p = os.path.join(out_dir, f"{name}_sample_accessions_{antibiotic}.json")
        with open(p, "w") as fh:
            json.dump(sorted(splits[name]), fh, indent=1)
        paths[name] = p
    p = os.path.join(out_dir, f"val_sample_accessions_{antibiotic}.json")
    with open(p, "w") as fh:
        json.dump(sorted(splits["val"]), fh, indent=1)
    paths["val"] = p
    return paths


def read_split_file(path: str) -> list:
    with open(path) as fh:
        obj = json.load(fh)
    if isinstance(obj, dict):
        for key in ("samples", "accessions", "ids"):
            if key in obj:
                return list(obj[key])
        return list(obj)
    return list(obj)
