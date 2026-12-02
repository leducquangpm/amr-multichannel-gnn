"""Training pool and test set.

The modelling stage needs two lists: the TRAINING POOL and the TEST SET. It
carves the validation set out of the pool itself, separately for every seed,
by sequence type (one fifth of the pool's STs, entire), so no clone sits on
both sides of the early-stopping decision and every seed sees a different
validation split. That is why this module does not produce a validation list:
a validation list written here would be split a second time downstream and
the model would train on a fraction of the pool.

The test set is held out once and never consulted again. The study's lists are
in ``data/splits/``; pass them whenever you reproduce the paper, because a
redrawn test set is not the test set the published numbers were measured on.
The study's test set is fixed with the cohort and is NOT ST-disjoint from
training. When no list is given, a test set is drawn here by whole sequence
types, which is ST-disjoint — a stricter split than the paper's.
"""

from __future__ import annotations

import json
import random

__all__ = ["pool_and_test", "read_split_file"]


def pool_and_test(samples: list, st_of: dict, test_frac: float = 0.20,
                  seed: int = 0, train_list: list | None = None,
                  test_list: list | None = None, log=print) -> dict:
    """Return ``{"train": [...], "test": [...], "unassigned": [...]}``.

    ``train`` is the training POOL (training + validation).

    * both lists given: used verbatim (restricted to the cohort); an isolate in
      neither is reported as unassigned rather than silently added to a side;
    * only ``test_list``: the pool is every other isolate;
    * neither: the test set is drawn by whole sequence types.
    """
    samples = list(samples)
    cohort = set(samples)

    def _restrict(ids, name):
        ids = list(dict.fromkeys(ids))
        unknown = [s for s in ids if s not in cohort]
        if unknown:
            log(f"  ! {len(unknown)} isolate(s) in the {name} list are not in "
                f"the cohort, e.g. {sorted(unknown)[:3]}")
        return {s for s in ids if s in cohort}

    if test_list:
        test_set = _restrict(test_list, "test")
        if train_list:
            pool_set = _restrict(train_list, "train")
            both = pool_set & test_set
            if both:
                raise AssertionError(
                    f"{len(both)} isolate(s) are in both the train and the test "
                    f"list, e.g. {sorted(both)[:3]}")
        else:
            pool_set = cohort - test_set
        log(f"  test set taken from the supplied list: {len(test_set)} isolates")
        if train_list:
            log(f"  training pool taken from the supplied list: "
                f"{len(pool_set)} isolates")
    else:
        if train_list:
            raise ValueError("a train list without a test list is ambiguous; "
                             "supply both, or the test list alone")
        rng = random.Random(seed)
        by_st = {}
        for s in samples:
            by_st.setdefault(st_of.get(s, "unknown"), []).append(s)
        sts = sorted(by_st)
        rng.shuffle(sts)
        n_target = int(round(test_frac * len(samples)))
        test_set, taken = set(), 0
        for st in sts:
            if taken >= n_target:
                break
            test_set.update(by_st[st])
            taken += len(by_st[st])
        pool_set = cohort - test_set
        log(f"  test set drawn by sequence type: {len(test_set)} isolates, "
            f"{len({st_of.get(s) for s in test_set})} STs (ST-disjoint)")

    train = [s for s in samples if s in pool_set]
    test = [s for s in samples if s in test_set]
    unassigned = [s for s in samples if s not in pool_set and s not in test_set]
    log(f"  training pool {len(train)} · test {len(test)}"
        + (f" · in neither list {len(unassigned)}" if unassigned else "")
        + "   (validation is carved from the pool per seed, by ST)")
    return {"train": train, "test": test, "unassigned": unassigned}


def read_split_file(path: str) -> list:
    with open(path) as fh:
        obj = json.load(fh)
    if isinstance(obj, dict):
        for key in ("samples", "accessions", "ids"):
            if key in obj:
                return list(obj[key])
        return list(obj)
    return list(obj)
