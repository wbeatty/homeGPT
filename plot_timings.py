"""Two charts of time per token, to compare each label.

timings.png      histogram for each label, with the median and p99 marked
token_order.png  time of each token, in the order they were generated

Record data with `make bench LABEL=name`, then run `make plot`.
Only bench runs are used, because the time per token depends on the text length:
comparing runs of different lengths would say nothing about the optimization.
Runs that share a label are pooled.
"""

import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

DATA, HISTOGRAM, ORDER = "token_timings.csv", "timings.png", "token_order.png"
BENCH = ("5", "100")    # prompt_tokens, new_tokens of `make bench`

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# colorblind-safe in this order
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def load():
    """{label: times in ms}, in the order the labels were first recorded."""
    times = {}
    try:
        with open(DATA, newline="") as file:
            for row in csv.DictReader(file):
                if (row["prompt_tokens"], row["new_tokens"]) == BENCH:
                    times.setdefault(row["label"], []).append(float(row["ms"]))
    except FileNotFoundError:
        pass
    if not times:
        sys.exit("no bench runs yet, record one with: make bench LABEL=name")
    return {label: np.array(ms) for label, ms in times.items()}


def style(ax):
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(which="both", colors=MUTED, length=0)


def format_log(axis):
    axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def plot_histograms(times, stats):
    # log scale, so a 10x speedup is the same distance anywhere on the axis
    everything = np.concatenate(list(times.values()))
    low, high = everything.min() / 1.15, everything.max() * 1.15
    bins = np.geomspace(low, high, 41)

    fig, axes = plt.subplots(len(times), 1, sharex=True, squeeze=False,
                             figsize=(9, 1.3 + 2.1 * len(times)), layout="constrained")
    fig.suptitle("Time per token", x=0.01, ha="left", fontsize=14, weight="bold", color=INK)

    for ax, (label, ms) in zip(axes[:, 0], times.items()):
        ax.hist(ms, bins=bins, weights=np.full(len(ms), 100 / len(ms)), color=COLORS[0], edgecolor="white", linewidth=1)

        # median label on the left of its line and p99 on the right, so they can't collide
        median, p99 = stats[label]
        for value, name, line, side, offset in ((median, "median", "-", "right", -5), (p99, "p99", "--", "left", 5)):
            ax.axvline(value, color=INK, linestyle=line, linewidth=1.5)
            ax.annotate(f"{name} {value:,.3g} ms" if value < 100 else f"{name} {value:,.0f} ms",
                        (value, 1), xycoords=("data", "axes fraction"), xytext=(offset, -4),
                        textcoords="offset points", ha=side, va="top", fontsize=9, color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85})

        ax.set_title(f"{label}  ({len(ms)} tokens)", loc="left", fontsize=11, color=INK)
        ax.set_ylabel("% of tokens", color=MUTED)
        style(ax)

        # each row has its own height scale, or one narrow spike would flatten the rest
        # the extra height is room for the labels above the bars
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)

    # leave room on both sides for the median and p99 labels
    margin = (high / low) ** 0.15
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xlim(low / margin, high * margin)
    bottom = axes[-1, 0]
    format_log(bottom.xaxis)
    bottom.set_xlabel("ms per token (log scale)", color=MUTED)

    fig.savefig(HISTOGRAM, dpi=160, facecolor="white")


def plot_order(times):
    labels = list(times)
    if len(labels) > len(COLORS):    # keep the first label and the newest ones
        labels = labels[:1] + labels[1 - len(COLORS):]
        print(f"{ORDER} only shows {', '.join(labels)}")

    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    fig.suptitle("Time of each token, in the order generated",
                 x=0.01, ha="left", fontsize=14, weight="bold", color=INK)

    for label, color in zip(labels, COLORS):
        runs = times[label].reshape(-1, int(BENCH[1]))    # one row per run
        order = np.arange(1, runs.shape[1] + 1)
        ax.fill_between(order, runs.min(0), runs.max(0), color=color, alpha=0.2, linewidth=0)
        count = f"{len(runs)} run" + ("s" if len(runs) > 1 else "")
        ax.plot(order, np.median(runs, 0), color=color, linewidth=2, label=f"{label} ({count})")

    ax.set_yscale("log")
    format_log(ax.yaxis)
    style(ax)
    ax.set_xlim(1, int(BENCH[1]))
    ax.set_xticks([1, *range(10, int(BENCH[1]) + 1, 10)])
    ax.set_xlabel("token number", color=MUTED)
    ax.set_ylabel("ms (log scale)", color=MUTED)
    ax.set_title("Line: median of the runs. Shaded: fastest to slowest run.", loc="left", fontsize=10, color=MUTED)
    # beside the plot, so it can't cover a line
    fig.legend(loc="outside right upper", frameon=False, labelcolor=INK)

    fig.savefig(ORDER, dpi=160, facecolor="white")


def main():
    times = load()
    stats = {label: np.percentile(ms, [50, 99]) for label, ms in times.items()}

    plot_histograms(times, stats)
    plot_order(times)

    first = next(iter(stats))
    width = max(map(len, [*times, "label"]))
    print(f"{'label':<{width}}  {'tokens':>6}  {'median ms':>9}  {'p99 ms':>8}  median speedup vs {first}")
    for label, (median, p99) in stats.items():
        print(f"{label:<{width}}  {len(times[label]):>6}  {median:>9.1f}  {p99:>8.1f}  {stats[first][0] / median:.2f}x")
    print(f"saved {HISTOGRAM} and {ORDER}")


if __name__ == "__main__":
    main()
