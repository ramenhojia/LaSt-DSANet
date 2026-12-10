"""Collect results/<experiment>/seed*.json into one table + paired comparisons vs baseline.

Outputs results/exp1_runs.csv (one row per run), results/exp1_summary.csv (mean/std per
experiment), results/exp1_paired.csv (same-seed differences vs baseline, t 95% CI over
seeds) and results/exp1_summary.md.
--prefix nv_ summarizes the no-validation setting (nv_baseline, nv_exp1_*) into results/nv_exp1_*.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["baseline", "exp1_classification_fixed", "exp1_detection_fixed",
         "exp1_classification_learnable", "exp1_detection_learnable"]
METRICS = ["mAP_avg", "AP1", "AUC1", "AP2", "AUC2", "fall_type_acc",
           "mAP@0.1", "mAP@0.2", "mAP@0.3", "mAP@0.4", "mAP@0.5"]
PRIMARY = "mAP_avg"


def main(results_dir=ROOT / "results", prefix=""):
    order = [prefix + n for n in ORDER]
    out = lambda f: results_dir / f"{prefix}{f}"  # noqa: E731
    rows = []
    for name in order:
        for f in sorted((results_dir / name).glob("seed*.json")):
            r = json.loads(f.read_text())
            row = {"experiment": name, "seed": r["seed"], "fusion_target": r["fusion_target"],
                   "alpha_mode": r["alpha_mode"], "alpha_final": r["alpha_final"], "best_epoch": r["best_epoch"],
                   "diverged": bool(r.get("diverged")),
                   "diverged_epoch": (r.get("diverged") or {}).get("epoch")}
            row.update({f"test_{m}": r["test"].get(m, np.nan) for m in METRICS})
            row.update({f"val_{m}": r.get("val", {}).get(m, np.nan) for m in ("mAP_avg", "AP1", "AUC1")})
            rows.append(row)
    if not rows:
        sys.exit("no results found")
    runs = pd.DataFrame(rows)
    runs.to_csv(out("exp1_runs.csv"), index=False)

    summ = []
    for name, g in runs.groupby("experiment", sort=False):
        s = {"experiment": name, "n_seeds": len(g), "n_diverged": int(g["diverged"].sum()),
             "alpha_final_mean": g["alpha_final"].mean()}
        for m in METRICS:
            s[f"{m}_mean"] = g[f"test_{m}"].mean()
            s[f"{m}_std"] = g[f"test_{m}"].std(ddof=1)
        summ.append(s)
    summ = pd.DataFrame(summ)
    summ.to_csv(out("exp1_summary.csv"), index=False)

    base = runs[runs.experiment == prefix + "baseline"].set_index("seed")
    paired = []
    for analysis in ("primary_exclude_diverged", "sensitivity_all_runs"):
        for name in order[1:]:
            g = runs[runs.experiment == name].set_index("seed")
            seeds = sorted(set(g.index) & set(base.index))
            if analysis.startswith("primary"):
                seeds = [x for x in seeds if not g.loc[x, "diverged"] and not base.loc[x, "diverged"]]
            if len(seeds) < 2:
                continue
            for m in METRICS:
                d = (g.loc[seeds, f"test_{m}"] - base.loc[seeds, f"test_{m}"]).to_numpy()
                ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)) if d.std() > 0 else (d.mean(), d.mean())
                paired.append({"analysis": analysis, "experiment": name, "metric": m, "n_seeds": len(d),
                               "seeds": " ".join(map(str, seeds)), "mean_diff": d.mean(),
                               "ci95_low": ci[0], "ci95_high": ci[1], "wins": int((d > 0).sum()), "ties": int((d == 0).sum())})
    paired = pd.DataFrame(paired)
    paired.to_csv(out("exp1_paired.csv"), index=False)

    lines = ["# Experiment 1 results (test split, original DSANet evaluation)", "",
             ("No validation: trained on all training videos, model after the last epoch."
              if prefix == "nv_" else "Checkpoints selected on the validation split (AP1).") + " Mean ± std over seeds.", "",
             "| experiment | runs (diverged) | mAP avg | AP1 | AUC1 | AP2 | AUC2 | fall-type acc | α final |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, s in summ.iterrows():
        f = lambda m: f"{s[m + '_mean']:.2f} ± {s[m + '_std']:.2f}"
        a = "–" if pd.isna(s["alpha_final_mean"]) else f"{s['alpha_final_mean']:.4f}"
        lines.append(f"| {s['experiment']} | {s['n_seeds']} ({s['n_diverged']}) | {f('mAP_avg')} | {f('AP1')} | {f('AUC1')} | {f('AP2')} | {f('AUC2')} | {f('fall_type_acc')} | {a} |")
    if len(paired):
        for analysis, title in (("primary_exclude_diverged", "Primary (pre-registered): seeds where neither run diverged"),
                                ("sensitivity_all_runs", "Sensitivity: all seeds (diverged runs evaluated at their " + ("last completed epoch" if prefix == "nv_" else "best pre-divergence checkpoint") + ")")):
            sub = paired[(paired.analysis == analysis) & paired.metric.isin([PRIMARY, "AP1", "AUC1", "fall_type_acc"])]
            lines += ["", f"## Paired difference vs baseline — {title}", "",
                      "| experiment | metric | n | Δ mean | 95% CI (t, over seeds) | wins/n |", "|---|---|---|---|---|---|"]
            for _, p in sub.iterrows():
                lines.append(f"| {p['experiment']} | {p['metric']} | {p['n_seeds']} | {p['mean_diff']:+.2f} | "
                             f"[{p['ci95_low']:+.2f}, {p['ci95_high']:+.2f}] | {p['wins']}/{p['n_seeds']} |")
        div = runs[runs.diverged]
        if len(div):
            lines += ["", "Diverged runs: " + ", ".join(f"{r.experiment} seed {r.seed} (epoch {r.diverged_epoch})" for r in div.itertuples())]
    alpha_rows = []
    for name in (prefix + "exp1_classification_learnable", prefix + "exp1_detection_learnable"):
        for f in sorted((results_dir / name).glob("seed*.json")):
            r = json.loads(f.read_text())
            for ep, a in enumerate(r.get("alpha_history", []), 1):
                alpha_rows.append({"experiment": name, "seed": r["seed"], "epoch": ep, "alpha": a})
    if alpha_rows:
        al = pd.DataFrame(alpha_rows)
        al.to_csv(out("exp1_alpha_history.csv"), index=False)
        piv = al.groupby(["experiment", "epoch"])["alpha"].agg(["mean", "std", "min", "max"]).reset_index()
        lines += ["", "## Learnable α after each epoch (before the original reload-best step; mean ± std over seeds)", "",
                  "| experiment | epoch | α mean ± std | min | max |", "|---|---|---|---|---|"]
        for _, q in piv.iterrows():
            lines.append(f"| {q['experiment']} | {q['epoch']} | {q['mean']:.4f} ± {q['std']:.4f} | {q['min']:.4f} | {q['max']:.4f} |")
    out("exp1_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="")
    main(prefix=ap.parse_args().prefix)
