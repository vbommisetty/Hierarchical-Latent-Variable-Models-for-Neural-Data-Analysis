"""Draw the figures in the README from the saved comparison and one example recording."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_models import BIN, load_counts
from gpfa import TwoRegionGPFA
from ibl_public import find_recording

INK, QUIET, GREY, BLUE, ORANGE = "#191919", "#666666", "#b5b5b5", "#257de0", "#f47230"
MODELS = ["PCCA", "Ridge", "GPFA", "FA"]
NAMES = {"PCCA": "PCCA\n(2025 model, corrected)", "Ridge": "Ridge regression\n(no hidden signals)",
         "GPFA": "GPFA\n(smooth hidden signals)", "FA": "Factor analysis\n(GPFA without smoothness)"}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=QUIET, length=0)


def comparison_figure(table, path):
    """One dot per recording for every model, with the wrong-trial control."""
    wide = table.pivot_table(index="recording", columns=["model", "condition"],
                             values="variance_explained") * 100
    fig, ax = plt.subplots(figsize=(8, 4.4))
    jitter = np.linspace(-0.12, 0.12, len(wide))
    for row, model in enumerate(MODELS):
        for condition, color, offset in (("shifted", GREY, 0.2), ("aligned", BLUE, -0.2)):
            values = wide[model, condition].to_numpy()
            y = row + offset
            ax.scatter(values, y + jitter, s=22, color=color, alpha=0.45, linewidth=0)
            ax.plot([values.mean()] * 2, [y - 0.17, y + 0.17], color=color, linewidth=3)
            ax.text(values.mean(), y - 0.2, f"{values.mean():.1f}%", ha="center", va="bottom",
                    fontsize=9, color=INK)
    ax.set_yticks(range(len(MODELS)), [NAMES[m] for m in MODELS])
    ax.set_ylim(len(MODELS) - 0.45, -0.75)
    ax.set_xlim(left=min(0, wide.min().min() - 1))
    ax.set_xlabel("SCiw variance explained on held-out trials, beyond the average response (%)",
                  color=QUIET)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=label) for c, label in
               ((BLUE, "Same trial"), (GREY, "Control: SCdg paired with a trial 10 later"))]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.4, 1.12), ncol=2,
              frameon=False, labelcolor=QUIET)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    style(ax)
    ax.tick_params(axis="y", labelcolor=INK)
    fig.savefig(path, dpi=200, bbox_inches="tight")


def latent_figure(recording, cache, path, size=(8, 4)):
    """Strongest shared signals, averaged over left and right choices."""
    (A, B), trials = load_counts(recording, cache)
    model = TwoRegionGPFA(*size).fit(A, B)
    # Rotate so signals are ordered by how much activity they explain.
    loadings = model.C[:, :model.n_shared]
    _, scale, rotation = np.linalg.svd(loadings, full_matrices=False)
    shared = np.einsum("jk,nkt->njt", scale[:, None] * rotation,
                       model.transform(A, B)[:, :model.n_shared])
    time = (np.arange(model.n_bins) + 0.5) * BIN - 0.5
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for i, ax in enumerate(axes):
        for choice, color, label in ((1, BLUE, "Chose left stimulus"),
                                     (-1, ORANGE, "Chose right stimulus")):
            group = shared[trials["choice"].to_numpy() == choice, i]
            mean, sem = group.mean(axis=0), group.std(axis=0) / np.sqrt(len(group))
            ax.fill_between(time, mean - 2 * sem, mean + 2 * sem, color=color, alpha=0.2, lw=0)
            ax.plot(time, mean, color=color, linewidth=2, label=label)
        ax.axvline(0, color=GREY, linewidth=1, linestyle="--")
        ax.set_title(f"Shared signal {i + 1}", fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Seconds from stimulus", color=QUIET)
        style(ax)
    axes[0].set_ylabel("Difference from the\naverage trial (a.u.)", color=QUIET)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               labelcolor=QUIET)
    fig.savefig(path, dpi=200)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="data")
    parser.add_argument("--example", default="KS022", help="recording to draw signals for")
    args = parser.parse_args()
    comparison_figure(pd.read_csv("results/model_comparison.csv"), "results/model_comparison.png")
    recording = find_recording(args.example)
    model = latent_figure(recording, args.cache, "results/shared_signals.png")
    timescales = np.sort(model.timescales[:model.n_shared]) * BIN * 1000
    print("shared timescales (ms):", timescales.round().astype(int).tolist())


if __name__ == "__main__":
    main()
