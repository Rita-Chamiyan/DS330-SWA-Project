
import csv
import json
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run import (
    Config,
    METHODS,
    build_datasets,
    loader,
    model_from_state,
    safe_torch_load,
    recalibrate_bn,
    evaluate,
    device_from_arg,
)

ROOT = Path("runs")
OUT = ROOT / "analysis" / "loss_landscape"

LABELS = {
    "A_standard_sgd": "Standard SGD",
    "B_constant_sgd": "Constant LR",
    "C_constant_swa": "Constant LR + SWA",
    "D_cyclic_sgd": "Cyclical LR",
    "E_cyclic_swa": "Cyclical LR + SWA",
}


def make_direction(model, seed):
    generator = torch.Generator().manual_seed(seed)
    directions = {}

    for name, param in model.named_parameters():
        w = param.detach().cpu()

        d = torch.randn(
            w.shape,
            generator=generator,
            dtype=w.dtype
        )

        # Filter-wise normalization for convolutional
        # and fully connected weights.
        if w.ndim >= 2:
            wf = w.reshape(w.shape[0], -1)
            df = d.reshape(d.shape[0], -1)

            scale = (
                wf.norm(dim=1, keepdim=True)
                / df.norm(dim=1, keepdim=True).clamp_min(1e-12)
            )

            d = (df * scale).reshape_as(w)

        else:
            # Keep BatchNorm affine parameters and biases fixed.
            d = torch.zeros_like(w)

        directions[name] = d

    return directions


@torch.no_grad()
def perturb(model, original, direction, alpha):
    model.load_state_dict(original)

    for name, param in model.named_parameters():
        param.add_(
            direction[name].to(param.device),
            alpha=float(alpha)
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[11, 22, 33])
    parser.add_argument("--directions", type=int, default=3)
    parser.add_argument("--points", type=int, default=11)
    args = parser.parse_args()

    if args.directions < 1 or args.points < 3 or args.points % 2 == 0:
        raise ValueError("Use at least one direction and an odd number of points >= 3")

    device = device_from_arg(args.device)
    OUT.mkdir(parents=True, exist_ok=True)

    alphas = np.linspace(-0.5, 0.5, args.points)
    rows = []

    for seed in args.seeds:
        seed_dir = ROOT / f"seed_{seed}"

        record = json.loads(
            (seed_dir / "config.json").read_text()
        )
        cfg = Config(**record["config"])

        _, train_plain, val, _, _, _ = build_datasets(
            Path("data"), cfg
        )

        cal_loader = loader(train_plain, cfg.batch_size)
        val_loader = loader(val, cfg.batch_size)

        for method in METHODS:
            path = (
                seed_dir / "evaluated_models"
                / f"{method}.pt"
            )

            original = safe_torch_load(path)
            model = model_from_state(original, device)

            baseline = evaluate(model, val_loader, device)

            for direction_id in range(args.directions):

                model.load_state_dict(original)

                direction = make_direction(
                    model,
                    seed * 10000 + direction_id
                )

                for alpha in alphas:

                    perturb(
                        model, original, direction, alpha
                    )

                    if abs(alpha) < 1e-12:
                        result = baseline
                    else:
                        # Recompute BN statistics using
                        # training images only.
                        recalibrate_bn(
                            model, cal_loader, device
                        )

                        result = evaluate(
                            model, val_loader, device
                        )

                    rows.append({
                        "seed": seed,
                        "method": method,
                        "direction": direction_id,
                        "alpha": float(alpha),
                        "val_loss": result["loss"],
                        "loss_increase": (
                            result["loss"] - baseline["loss"]
                        ),
                        "val_accuracy_pct": (
                            result["accuracy_pct"]
                        ),
                    })

                    print(
                        f"Seed={seed} "
                        f"{method} "
                        f"Direction={direction_id + 1} "
                        f"alpha={alpha:.2f} "
                        f"loss={result['loss']:.4f}",
                        flush=True
                    )

    csv_path = OUT / "landscape_results.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    for metric, ylabel, filename in [
        (
            "val_loss",
            "Validation loss",
            "figure7_loss_landscape.png"
        ),
        (
            "loss_increase",
            "Increase in validation loss",
            "figure8_loss_sensitivity.png"
        ),
        (
            "val_accuracy_pct",
            "Validation accuracy (%)",
            "figure9_accuracy_sensitivity.png"
        ),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))

        for method in METHODS:
            seed_curves = []

            for seed in args.seeds:
                curve = []

                for alpha in alphas:
                    values = [
                        r[metric] for r in rows
                        if r["method"] == method
                        and r["seed"] == seed
                        and np.isclose(r["alpha"], alpha)
                    ]
                    curve.append(np.mean(values))

                seed_curves.append(curve)

            seed_curves = np.array(seed_curves)
            mean = seed_curves.mean(axis=0)

            line, = ax.plot(
                alphas,
                mean,
                marker="o",
                markersize=3,
                label=LABELS[method]
            )

            if len(args.seeds) > 1:
                sd = seed_curves.std(axis=0, ddof=1)

                ax.fill_between(
                    alphas,
                    mean - sd,
                    mean + sd,
                    color=line.get_color(),
                    alpha=0.10
                )

        ax.axvline(0, color="gray", linestyle="--")
        ax.set_xlabel("Normalized weight perturbation")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " under weight perturbations")
        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=300)
        plt.close(fig)

    print(f"Results saved to {OUT}")


if __name__ == "__main__":
    main()
