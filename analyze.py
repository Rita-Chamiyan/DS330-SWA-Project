"""Aggregate per-seed results into reproducible tables and paper-ready plots.

Plots are generated from REAL run outputs. Never from illustrative values.
"""
from __future__ import annotations
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {
    "A_standard_sgd": "Standard SGD",
    "B_constant_sgd": "Constant LR",
    "C_constant_swa": "Constant LR + SWA",
    "D_cyclic_sgd": "Cyclical LR",
    "E_cyclic_swa": "Cyclical LR + SWA",
}
ORDER = list(NAMES)


def read_csv(path: Path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate(rows, keys, numeric_cols):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    out = []
    for key, sample in sorted(groups.items()):
        line = {col: val for col, val in zip(keys, key)}
        line["n_seeds"] = len(sample)
        for col in numeric_cols:
            vals = np.array([float(s[col]) for s in sample], dtype=float)
            line[f"{col}_mean"] = float(vals.mean())
            line[f"{col}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        out.append(line)
    return out


def accuracy_figure(rows, target, output):
    series = {}
    for method in ORDER:
        vals = np.array([float(row[target]) for row in rows if row["method"] == method], dtype=float)
        if len(vals):
            series[method] = vals
    if len(series) != 5:
        raise ValueError("Need all five approaches to draw main figure")
    fig, ax = plt.subplots(figsize=(8.3, 4.2), constrained_layout=True)
    x = np.arange(len(ORDER))
    means = np.array([series[m].mean() for m in ORDER])
    sd = np.array([series[m].std(ddof=1) if len(series[m]) > 1 else 0 for m in ORDER])
    # Dot/error-bar plot avoids exaggerating differences in truncated bar charts.
    ax.errorbar(x, means, yerr=sd, fmt="o", capsize=5, markersize=6, linewidth=1.6)
    for i, m in enumerate(ORDER):
        ax.scatter(np.repeat(x[i], len(series[m])) + np.linspace(-0.06, .06, len(series[m])),
                   series[m], s=12, alpha=.45)
    ax.set_xticks(x, [NAMES[m] for m in ORDER], rotation=15, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Five controlled methods — mean ± SD across seeds")
    lo = min(np.min(means - sd), min(np.min(a) for a in series.values()))
    hi = max(np.max(means + sd), max(np.max(a) for a in series.values()))
    ax.set_ylim(max(0, lo-1.5), min(100, hi+1.5))
    ax.grid(axis="y", alpha=.25)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def ablation_figure(rows, output):
    fig, ax = plt.subplots(figsize=(7.6, 4.4), constrained_layout=True)
    groups = {"constant_matched": "Constant LR + SWA", "cyclic": "Cyclical LR + SWA"}
    for schedule, label in groups.items():
        part = [r for r in rows if r["schedule"] == schedule]
        if not part:
            continue
        by_k = defaultdict(list)
        for row in part:
            by_k[int(row["n_checkpoints"])].append(float(row["val_accuracy_pct"]))
        xx = sorted(by_k)
        means = [np.mean(by_k[k]) for k in xx]
        errs = [np.std(by_k[k], ddof=1) if len(by_k[k]) > 1 else 0 for k in xx]
        ax.errorbar(xx, means, yerr=errs, marker="o", capsize=4, label=label)
    ax.set_xlabel("Number of averaged checkpoints (3-epoch spacing)")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("Checkpoint-window ablation (validation only)")
    ax.set_xticks(sorted({int(r["n_checkpoints"]) for r in rows if r["schedule"] in groups}))
    ax.legend()
    ax.grid(alpha=.25)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def delta_table(rows, metric):
    by_seed = defaultdict(dict)
    for row in rows:
        by_seed[int(row["seed"])][row["method"]] = float(row[metric])
    data = []
    for seed, d in sorted(by_seed.items()):
        if set(ORDER) != set(d):
            raise ValueError(f"Incomplete method results for seed {seed}")
        data.append({"seed": seed,
            "constant_swa_minus_constant_final_pp": d["C_constant_swa"] - d["B_constant_sgd"],
            "cyclic_swa_minus_cyclic_final_pp": d["E_cyclic_swa"] - d["D_cyclic_sgd"],
            "constant_swa_minus_standard_pp": d["C_constant_swa"] - d["A_standard_sgd"],
            "cyclic_swa_minus_standard_pp": d["E_cyclic_swa"] - d["A_standard_sgd"]})
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", type=Path, default=Path("runs"))
    p.add_argument("--seeds", type=int, nargs="+", default=[11,22,33])
    p.add_argument("--mode", choices=("validation", "test"), default="validation")
    args = p.parse_args()
    dest = args.output_root / "analysis" / args.mode
    dest.mkdir(parents=True, exist_ok=True)
    main_rows, ablation_rows = [], []
    for seed in args.seeds:
        seed_dir = args.output_root / f"seed_{seed}"
        suffix = "validation_main.csv" if args.mode == "validation" else "test_main.csv"
        main_rows += read_csv(seed_dir / suffix)
        ablation_rows += read_csv(seed_dir / "validation_ablations.csv")
    accuracy = "val_accuracy_pct" if args.mode == "validation" else "test_accuracy_pct"
    loss = "val_loss" if args.mode == "validation" else "test_loss"
    agg = aggregate(main_rows, ("method",), (accuracy, loss))
    write_csv(dest / "comparison_summary.csv", agg)
    write_csv(dest / "paired_deltas_per_seed.csv", delta_table(main_rows, accuracy))
    accuracy_figure(main_rows, accuracy, dest / "figure1_five_methods.png")
    ablation_figure(ablation_rows, dest / "figure2_validation_window_ablation.png")
    write_csv(dest / "validation_ablation_summary.csv", aggregate(ablation_rows, ("schedule", "n_checkpoints"),
                                                                    ("val_accuracy_pct", "val_loss")))
    with (dest / "NOTES.txt").open("w", encoding="utf8") as f:
        f.write("Mean ± sample SD from the listed seeds. With one seed, SD is undefined.\n")
        f.write("Window ablation uses validation data, even in test-mode analysis.\n")
        f.write("Constant- and cyclic-LR primary SWA models use matched 3-epoch checkpoint spacing.\n")
        f.write("Paper-style constant-LR averaging over every epoch is extra validation-only diagnostic.\n")
        f.write("Main plot y-axis may be truncated; inspect plotted raw values and paired deltas.\n")
        f.write("Training loss is NOT weight-decayed objective; it is unaugmented empirical cross-entropy.\n")
    print("Saved tables/figures to", dest)


if __name__ == "__main__":
    main()
