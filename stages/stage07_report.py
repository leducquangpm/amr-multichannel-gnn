#!/usr/bin/env python3
"""Stage 07 — results directories -> one report.

Reads the CSV tables written by the modelling stage, across one or more run
directories, and writes ``report.md`` plus ``report_tables/*.csv``.

Design rules, because a results report is easy to make dishonest by accident:

* Every number carries the run it came from. Mixing a reference arm's numbers
  from one run with the comparison arms' from another is the single easiest way
  to manufacture a difference, and it is invisible in the finished table.
* Paired comparisons are computed from per-seed values, never from arm means,
  and are reported with an interval and the number of seeds that agree. With
  five seeds an exact sign-flip test cannot go below p = 2/2^5 = 0.0625, so the
  floor is printed rather than left for the reader to rediscover.
* Anything the report cannot verify is stated as missing rather than skipped.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import glob
import itertools
import json
import math
import os
import statistics as stats

TABLES = {
    "cohort": "t1_cohort",
    "graph": "t2_graph_filter",
    "channels": "t3_channels",
    "absent": "t3b_absent_nodes",
    "containment": "t4_containment",
    "baselines": "t6_baselines",
    "baselines_amr_free": "t6b_baselines_amr_free",
    "gbm": "t6c_baseline_gbm_perdrug",
    "gbm_paired": "t6d_gnn_vs_gbm_paired",
    "gbm_hparams": "t6e_gbm_selected_hyperparams",
    "decomposition": "t6_decomposition",
    "perdrug": "t7_perdrug",
    "seeds": "t8_seeds",
    "concentration": "t9_d1",
    "bootstrap": "t15_perdrug_bootstrap",
    "orthogonality": "t16_plaus_vs_margin",
    "config": "r4_run_config",
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


# Tables whose name extends another table's name. Without this list the glob
# for "t1_cohort_*" would pick up t1_cohort_totals.csv.
_LONGER = ("t1_cohort_totals", "t6_baselines_meta")


def find(run_dir, stem):
    exact = os.path.join(run_dir, f"{stem}.csv")
    if os.path.exists(exact):
        return exact
    hits = [h for h in sorted(glob.glob(os.path.join(run_dir, f"{stem}_*.csv")))
            if not any(o != stem and o.startswith(stem + "_")
                       and os.path.basename(h).startswith(o) for o in _LONGER)]
    return hits[0] if hits else None


def load_run(run_dir):
    out = {"dir": run_dir, "name": os.path.basename(run_dir.rstrip("/")),
           "missing": []}
    for key, stem in TABLES.items():
        p = find(run_dir, stem)
        if p is None:
            out["missing"].append(stem)
            out[key] = None
        else:
            out[key] = read_csv(p)
    return out


def f(x, nd=4):
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return float("nan")


def col(rows, name):
    return [f(r.get(name)) for r in (rows or [])]


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def paired(a_seeds, b_seeds, key):
    """Exact sign-flip test on the per-seed differences a - b."""
    ka = {int(r["seed"]): f(r.get(key)) for r in a_seeds}
    kb = {int(r["seed"]): f(r.get(key)) for r in b_seeds}
    seeds = sorted(set(ka) & set(kb))
    d = [ka[s] - kb[s] for s in seeds if ka[s] == ka[s] and kb[s] == kb[s]]
    n = len(d)
    if n < 2:
        return None
    m = sum(d) / n
    sd = stats.stdev(d)
    se = sd / math.sqrt(n)
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
             7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(n, 1.96)
    hit = sum(1 for signs in itertools.product([1, -1], repeat=n)
              if abs(sum(x * s for x, s in zip(d, signs)) / n) >= abs(m) - 1e-12)
    return {"n": n, "diff": m, "lo": m - tcrit * se, "hi": m + tcrit * se,
            "p": hit / 2 ** n, "p_min": 2 / 2 ** n,
            "wins": sum(1 for x in d if x > 0)}


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True,
                    help="one or more run directories")
    ap.add_argument("--out", required=True, help="report.md to write")
    ap.add_argument("--reference", default=None,
                    help="run directory used as the paired reference "
                         "(default: the first)")
    a = ap.parse_args(argv)

    runs = [load_run(d) for d in a.results]
    by_name = {r["name"]: r for r in runs}
    ref = by_name.get(os.path.basename((a.reference or "").rstrip("/"))) or runs[0]
    tbl_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)),
                           "report_tables")
    os.makedirs(tbl_dir, exist_ok=True)

    L = []
    W = L.append
    W("# AmrChannelGNN — results report\n")
    W(f"Generated {datetime.date.today().isoformat()} from "
      f"{len(runs)} run director{'y' if len(runs) == 1 else 'ies'}.\n")

    # ── provenance ───────────────────────────────────────────────────────
    W("## 1. What was run\n")
    prov_rows = []
    for r in runs:
        c = (r["config"] or [{}])[0]
        prov_rows.append([r["name"], c.get("CHANNEL_MODE", "?"),
                          c.get("FAMILY_MODE", "?"),
                          c.get("SEEDS", "?"), c.get("n_samples", "?"),
                          c.get("n_test", "?"), c.get("GBM_BACKEND", "?")])
    W(md_table(["run", "channel_mode", "family_mode",
                "seeds", "n samples", "n test", "GBM backend"], prov_rows))
    if len({p[3] for p in prov_rows}) > 1:
        W("> **The runs do not share a seed list.** Every paired comparison "
          "below is therefore invalid; re-run the arms with identical seeds.\n")
    if len({p[4] for p in prov_rows}) > 1:
        W("> **The runs do not share a cohort size.** They are not comparable.\n")
    for r in runs:
        if r["missing"]:
            W(f"> `{r['name']}` is missing: {', '.join(r['missing'])}\n")

    # ── cohort ───────────────────────────────────────────────────────────
    c = (ref["config"] or [{}])[0]
    W("\n## 2. Cohort and graph\n")
    W(md_table(["quantity", "value"], [
        ["isolates", c.get("n_samples", "?")],
        ["sequence types", c.get("n_ST", "?")],
        ["drugs", c.get("n_drugs", "?")],
        ["observed label cells", c.get("label_cells_observed", "?")],
        ["label coverage", c.get("label_coverage", "?")],
        ["train / val / test", f"{c.get('n_train','?')} / "
                              f"{c.get('n_val','?')} / {c.get('n_test','?')}"],
        ["isolates in no split", c.get("n_unassigned", "?")],
        ["CDS nodes", c.get("n_cds_nodes", "?")],
        ["POINT:: pseudo-alleles", c.get("n_point_nodes", "?")],
        ["::absent pseudo-alleles", c.get("n_absent_nodes", "?")],
        ["carriage edges", c.get("n_carriage_edges", "?")],
        ["non-empty channels", c.get("n_channels_nonempty", "?")],
    ]))
    if str(c.get("n_unassigned", "0")) not in ("0", "?"):
        W(f"> {c['n_unassigned']} isolate(s) appear in no split. Report that "
          f"figure rather than rounding the split sizes to match the cohort.\n")

    ab = ref["absent"]
    if ab:
        W("\n### Loss nodes (`<gene>::absent`)\n")
        W("Carriers are counted on the unfiltered graph and grouped by gene, "
          "so a node does not depend on the prevalence filters. \"Absent\" "
          "means no CDS clustered under that gene name.\n\n")
        W(md_table(["gene", "clusters merged", "channel", "carriers", "absent",
                    "fraction absent", "built"],
                   [[r.get("gene"), r.get("n_clusters"), r.get("channel", ""),
                     r.get("n_carriers"), r.get("n_absent"),
                     f(r.get("frac_absent"), 3),
                     "yes" if str(r.get("built")) == "1"
                     else f"no ({r.get('reason', '')})"] for r in ab]))

    # ── per-drug ─────────────────────────────────────────────────────────
    W("\n## 3. Per-drug performance against the lineage floor\n")
    dec, boot, per = ref["decomposition"], ref["bootstrap"], ref["perdrug"]
    if dec and per:
        pl = {r["drug"]: r for r in per}
        bt = {r["drug"]: r for r in (boot or [])}
        rows = []
        for r in dec:
            d = r["drug"]
            b = bt.get(d, {})
            rows.append([d, b.get("n_test_paired", "—"),
                         f(r["bal_acc_ST_only"], 3),
                         f(b.get("bal_baseline", r["bal_acc_kNN_accessory"]), 3),
                         f(r["bal_acc_GNN"], 3),
                         f"+{f(b.get('margin', r['gain_over_kNN']), 3)}",
                         f"[{f(b.get('margin_ci_lo'), 3)}, "
                         f"{f(b.get('margin_ci_hi'), 3)}]" if b else "—",
                         f(pl[d]["auc_roc"], 3),
                         f"{100 * f(pl[d]['mech_plausibility']):.1f}%",
                         b.get("q_BH", "—")])
        means = ["**mean**", "", f(mean(col(dec, "bal_acc_ST_only")), 3),
                 f(mean([f(r.get("bal_baseline")) for r in (boot or [])]) if boot
                   else mean(col(dec, "bal_acc_kNN_accessory")), 3),
                 f(mean(col(dec, "bal_acc_GNN")), 3),
                 f"+{f(mean([f(r.get('margin')) for r in boot]) if boot else mean(col(dec,'gain_over_kNN')), 3)}",
                 "", f(mean(col(per, "auc_roc")), 3),
                 f"{100 * mean(col(per, 'mech_plausibility')):.1f}%", ""]
        W(md_table(["drug", "n", "ST only", "lineage kNN", "model", "margin",
                    "margin 95% CI", "AUC-ROC", "plausibility", "q (BH)"],
                   rows + [means]))
        with open(os.path.join(tbl_dir, "table1_perdrug.csv"), "w",
                  newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["drug", "n", "ST", "kNN", "model", "margin", "ci_lo",
                        "ci_hi", "auc", "plausibility", "q_BH"])
            for r in dec:
                d = r["drug"]; b = bt.get(d, {})
                w.writerow([d, b.get("n_test_paired", ""),
                            r["bal_acc_ST_only"],
                            b.get("bal_baseline", r["bal_acc_kNN_accessory"]),
                            r["bal_acc_GNN"], b.get("margin", r["gain_over_kNN"]),
                            b.get("margin_ci_lo", ""), b.get("margin_ci_hi", ""),
                            pl[d]["auc_roc"], pl[d]["mech_plausibility"],
                            b.get("q_BH", "")])
        if boot:
            nsig = sum(1 for r in boot if str(r.get("significant_q05")) == "1")
            W(f"\n{nsig} of {len(boot)} drugs have a margin different from zero "
              f"at q < 0.05 after Benjamini-Hochberg correction across the "
              f"panel.\n")
    else:
        W("*missing t6_decomposition or t7_perdrug*\n")

    # ── is the floor clean ───────────────────────────────────────────────
    af = ref["baselines_amr_free"]
    if af:
        W("\n### Is the lineage floor a disguised resistome model?\n")
        full = mean(col(af, "bal_acc_kNN_full"))
        d1 = mean(col(af, "bal_acc_kNN_no_amr_allele"))
        d2 = mean(col(af, "bal_acc_kNN_no_amr_family"))
        W(md_table(["baseline", "panel-mean balanced accuracy"], [
            ["kNN, full accessory genome", f(full, 4)],
            ["kNN, annotated alleles removed", f(d1, 4)],
            ["kNN, whole annotated families removed", f(d2, 4)]]))
        drop = full - d2
        if abs(drop) < 0.01:
            W(f"\nRemoving the resistome moves the floor by {drop:+.4f}. The "
              f"baseline is a lineage matcher, not a resistome model, so the "
              f"margin above is measured against lineage.\n")
        else:
            W(f"\nRemoving the resistome moves the floor by {drop:+.4f}. Report "
              f"the margin against the resistome-free baseline; the full one "
              f"flatters or penalises the model by roughly this much.\n")

    # ── flat reference model ─────────────────────────────────────────────
    gb, gp = ref["gbm"], ref["gbm_paired"]
    if gb:
        W("\n### Flat reference: gradient boosting on the same matrix\n")
        W("Not a floor but a reference: does a conventional flat model reach "
          "the same accuracy without the typed decomposition? Hyperparameters "
          "and the decision threshold are chosen per drug and seed on the "
          "validation split; `noamr` removes the same columns as the "
          "resistome-free kNN.\n\n")
        W(md_table(["", "panel-mean balanced accuracy"], [
            ["model", f(mean(col(gb, "bal_acc_GNN")), 4)],
            ["GBM, full matrix", f(mean(col(gb, "bal_acc_GBM_full")), 4)],
            ["GBM, resistome removed", f(mean(col(gb, "bal_acc_GBM_noamr")), 4)],
            ["kNN, resistome removed",
             f(mean(col(gb, "bal_acc_kNN_no_amr_family")), 4)]]))
        if gp:
            W("\n" + md_table(
                ["comparison", "paired diff", "95% CI", "seeds positive",
                 "sign-test p", "verdict"],
                [[r.get("comparison"), f(r.get("mean_diff"), 4),
                  f"[{f(r.get('ci95_lo'), 4)}, {f(r.get('ci95_hi'), 4)}]",
                  f"{r.get('n_positive')}/{r.get('n_seeds')}",
                  r.get("sign_test_p"), r.get("resolvable")] for r in gp]))
        with open(os.path.join(tbl_dir, "table_gbm_perdrug.csv"), "w",
                  newline="") as fh:
            w = csv.writer(fh)
            w.writerow(list(gb[0].keys()))
            for r in gb:
                w.writerow(list(r.values()))

    # ── concentration ────────────────────────────────────────────────────
    W("\n## 4. Where the evidence lands\n")
    conc = ref["concentration"]
    if conc:
        focus = [r for r in conc if str(r.get("is_focus")) == "1"] or conc
        r0 = focus[0]
        W(md_table(["quantity", "value"], [
            ["focus drug", r0.get("drug")],
            ["curated determinant nodes", r0.get("n_curated_nodes")],
            ["evidence mass on them",
             f"{100 * f(r0.get('attr_mass')):.1f}%"],
            ["degree-matched decoy",
             f"{100 * f(r0.get('null_degree')):.2f}%"],
            ["degree + lineage-matched decoy",
             f"{100 * f(r0.get('null_degree_and_lineage')):.2f}%"],
            ["lift over degree null", f"+{100 * f(r0.get('lift')):.1f}"],
            ["lift over lineage null",
             f"+{100 * f(r0.get('lift_vs_lineage_null')):.1f}"],
            ["effective nodes holding the mass", f(r0.get("n_effective_nodes"), 2)],
            ["prevalence null", f(r0.get("n_eff_prevalence_null"), 2)],
            ["ratio (lower = more concentrated)", f(r0.get("n_eff_vs_null"), 3)],
            ["share held by largest node",
             f"{100 * f(r0.get('top1_node_share')):.1f}%"],
            ["recall of curated symbols in top 50",
             f"{100 * f(r0.get('recall_at_50')):.1f}%"]]))
        cost = 100 * (f(r0.get("lift")) - f(r0.get("lift_vs_lineage_null")))
        W(f"\nMatching the decoys on lineage as well as degree costs the lift "
          f"{cost:.1f} points. That difference, not the raw lift, is what says "
          f"whether the concentration is a lineage signature.\n")
    else:
        W("*missing t9_d1*\n")

    # ── orthogonality ────────────────────────────────────────────────────
    orth = ref["orthogonality"]
    if orth:
        W("\n## 5. Do the two read-outs agree?\n")
        W(md_table(["x", "y", "drugs", "Spearman rho", "permutation p"],
                   [[r["x"], r["y"], r["n_drugs"], r["spearman_rho"],
                     r["p_permutation"]] for r in orth]))
        m = [r for r in orth if r["y"] == "margin_over_lineage"]
        if m and abs(f(m[0]["spearman_rho"])) < 0.3:
            W("\nMechanism plausibility and margin over the lineage floor are "
              "uncorrelated, so neither substitutes for the other and both "
              "must be reported.\n")

    # ── arms ─────────────────────────────────────────────────────────────
    if len(runs) > 1:
        W("\n## 6. Comparison between runs\n")
        W(f"Reference: `{ref['name']}`. Differences are paired by seed.\n")
        arms = []
        for r in runs:
            if r is ref or not r["seeds"]:
                continue
            row = [r["name"]]
            for key in ("mean_bal", "mean_plaus", "pc1", "min_corr",
                        "lift_focus", "neff_focus"):
                st = paired(r["seeds"], ref["seeds"], key)
                row.append("—" if st is None else
                           f"{st['diff']:+.4f} [{st['lo']:+.4f}, {st['hi']:+.4f}] "
                           f"p={st['p']:.4f} {st['wins']}/{st['n']}")
            arms.append(row)
        if arms:
            W(md_table(["run vs reference", "balanced accuracy",
                        "plausibility", "profile PC1 share",
                        "min profile correlation", "determinant lift",
                        "effective nodes"], arms))
            W("\nPC1 share and minimum correlation describe the "
              "drug-by-channel profile matrix P. A run with fewer non-empty "
              "channels (the single-channel ablation has three) makes any "
              "matrix look more uniform, so read those two columns as what "
              "the run can express, not as a measured collapse.\n")
            n_seed = len({int(s["seed"]) for s in ref["seeds"]})
            W(f"\nWith {n_seed} seeds an exact sign-flip test cannot go below "
              f"p = {2 / 2 ** n_seed:.4f} however clean the split, so that is "
              f"the floor, not a result. An interval containing zero means the "
              f"design did not resolve the difference — not that there is "
              f"none.\n")


    # ── ceiling ──────────────────────────────────────────────────────────
    cont = ref["containment"]
    if cont:
        W("\n## 7. What no attribution method could resolve\n")
        rows = [[r.get("symbol_a"), r.get("symbol_b"), r.get("kind"),
                 f(r.get("jaccard"), 3), f(r.get("containment"), 3),
                 r.get("n_a"), r.get("n_b")] for r in cont]
        W(md_table(["symbol A", "symbol B", "relation", "Jaccard",
                    "containment", "n(A)", "n(B)"], rows))
        W(f"\n{len(cont)} determinant pair(s) are statistically inseparable in "
          f"this cohort. Where one carrier set is nested inside another, no "
          f"attribution method separates their contributions from "
          f"observational data, and an L1 penalty keeps one while zeroing the "
          f"other. Rankings inside such a block are one entry, not a winner.\n")

    W("\n## 8. Files behind this report\n")
    for r in runs:
        n = len(glob.glob(os.path.join(r["dir"], "*.csv")))
        W(f"- `{r['dir']}` — {n} CSV tables\n")
    W(f"\nExtracted tables: `{tbl_dir}`\n")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("".join(L))
    print(f"stage 07: wrote {a.out} ({len(''.join(L)):,} chars) and {tbl_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
