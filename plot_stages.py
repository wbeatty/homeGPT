"""Where the time goes: each stage's share of the time per token, and its histogram.

Stages are sorted with the slowest first, and darker means more time.

Record data with `make bench LABEL=name`, then run `make plot-stages LABEL=name`.
Without a label it uses the newest one. The first token of each run is left out,
because it processes the whole prompt instead of one token.
"""

import csv
import sys

import numpy as np

from plot_timings import BENCH, INK, MUTED, format_log, plt, style

DATA, OUTPUT = "stage_timings.csv", "stages.png"

# light to dark blue
SHADES = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]


def load(label):
    """(label, {stage: times in ms}), with the stages in the order they were logged."""
    try:
        with open(DATA, newline="") as file:
            rows = [r for r in csv.DictReader(file) if (r["prompt_tokens"], r["new_tokens"]) == BENCH]
    except FileNotFoundError:
        rows = []
    if not rows:
        sys.exit("no stage timings yet, record some with: make bench LABEL=name")

    label = label or rows[-1]["label"]
    stages = {}
    for row in rows:
        if row["label"] == label and row["token_index"] != "0":
            stages.setdefault(row["stage"], []).append(float(row["ms"]))
    if not stages:
        sys.exit(f"no stage timings for {label}")
    return label, {stage: np.array(ms) for stage, ms in stages.items()}


def main():
    label, stages = load(sys.argv[1] if len(sys.argv) > 1 else None)
    stages = dict(sorted(stages.items(), key=lambda item: -item[1].mean()))
    means = {stage: ms.mean() for stage, ms in stages.items()}
    total, slowest = sum(means.values()), max(means.values())
    count = len(next(iter(stages.values())))

    everything = np.concatenate(list(stages.values()))
    low, high = everything.min() / 1.1, everything.max() * 1.1
    bins = np.geomspace(low, high, 61)

    # one row per stage: its share of the time on the left, its histogram on the right
    fig, axes = plt.subplots(len(stages), 2, sharex="col", figsize=(12, 1.3 + 1.25 * len(stages)),
                             width_ratios=[1, 1.7], layout="constrained")
    fig.suptitle(f"Where each token's time goes: {label} ({total:.1f} ms average, {count} tokens)",
                 x=0.01, ha="left", fontsize=14, weight="bold", color=INK)
    axes[0, 0].set_title("Average time, and share of the total", loc="left", fontsize=11, color=MUTED)
    axes[0, 1].set_title("How much it varies between tokens", loc="left", fontsize=11, color=MUTED)

    print(f"{'stage':<18}{'median ms':>10}{'p99 ms':>9}{'share of time':>15}")
    for (bar, hist), (stage, ms) in zip(axes, stages.items()):
        median, p99 = np.percentile(ms, [50, 99])
        mean = means[stage]
        share = 100 * mean / total
        color = SHADES[round(mean / slowest * (len(SHADES) - 1))]
        print(f"{stage:<18}{median:>10.2f}{p99:>9.2f}{share:>14.0f}%")

        bar.barh(0, mean, height=0.45, color=color)
        bar.annotate(f"{share:.0f}%", (mean, 0), xytext=(6, 0), textcoords="offset points",
                     va="center", fontsize=15, weight="bold", color=INK)
        bar.annotate(f"{mean:.2f} ms", (mean, 0), xytext=(50, 0), textcoords="offset points",
                     va="center", fontsize=10, color=MUTED)
        bar.set_yticks([0], [stage])
        bar.set_ylim(-0.6, 0.6)
        bar.spines[["top", "right", "bottom"]].set_visible(False)
        bar.tick_params(axis="x", length=0, labelbottom=False)
        bar.tick_params(axis="y", length=0, labelsize=12, labelcolor=INK)

        hist.hist(ms, bins=bins, weights=np.full(len(ms), 100 / len(ms)), color=color, edgecolor="white", linewidth=1)
        # median label on the left of its line and p99 on the right, so they can't collide
        for value, name, line, side, offset in ((median, "median", "-", "right", -5), (p99, "p99", "--", "left", 5)):
            hist.axvline(value, color=INK, linestyle=line, linewidth=1.5)
            hist.annotate(f"{name} {value:.2f} ms", (value, 1), xycoords=("data", "axes fraction"),
                          xytext=(offset, -4), textcoords="offset points", ha=side, va="top", fontsize=9, color=INK,
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85})
        style(hist)
        hist.set_yticks([])    # only the shape and position matter here
        hist.set_ylim(0, hist.get_ylim()[1] * 1.4)    # room for the labels above the bars

    axes[0, 0].set_xlim(0, slowest * 1.5)    # room for the labels after the bars

    # leave room on both sides for the median and p99 labels
    margin = (high / low) ** 0.12
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_xlim(low / margin, high * margin)
    format_log(axes[-1, 1].xaxis)
    axes[-1, 1].set_xlabel("ms per token (log scale)", color=MUTED)

    fig.savefig(OUTPUT, dpi=160, facecolor="white")
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
