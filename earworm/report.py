"""Figures for the README, drawn from results/evaluation.json."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#1f2328", "#6e7781", "#e6e8eb"
COLORS = {"perfect": "#8c959f", "basic_pitch": "#1db954", "pyin": "#0969da"}
LABELS = {"perfect": "Perfect transcription (ceiling)", "basic_pitch": "Basic Pitch (Spotify)", "pyin": "pYIN (baseline)"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8c959f")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def accuracy_figure(res: dict, path: Path) -> Path:
    levels = list(res["main"])
    names = list(COLORS)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), sharey=True)
    for ax, metric, title in zip(axes, ("top1", "top10"), ("Right tune ranked first", "Right tune in the top 10")):
        x = np.arange(len(levels))
        w = 0.26
        for k, n in enumerate(names):
            vals = [res["main"][lv][n]["two_stage"][metric] for lv in levels]
            ci = np.array([res["main"][lv][n]["two_stage"][metric + "_ci"] for lv in levels])
            err = np.vstack([np.array(vals) - ci[:, 0], ci[:, 1] - np.array(vals)])
            ax.bar(x + (k - 1) * w, vals, w * 0.92, color=COLORS[n], label=LABELS[n], yerr=err,
                   error_kw=dict(ecolor="#57606a", lw=0.8, capsize=2))
            for xi, v, hi in zip(x + (k - 1) * w, vals, ci[:, 1]):
                ax.text(xi, hi + 0.015, f"{v:.0%}", ha="center", fontsize=8, color=INK)
        ax.set_xticks(x, [f"{lv.capitalize()} singer" for lv in levels])
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def length_figure(res: dict, path: Path) -> Path:
    d = res["by_length_average_singer_basic_pitch"]
    secs = [float(s) for s in d]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for metric, color, label in (("top10", "#1db954", "In the top 10"), ("top1", "#0b7a3b", "Ranked first")):
        v = [d[s][metric] for s in d]
        ci = np.array([d[s][metric + "_ci"] for s in d])
        ax.fill_between(secs, ci[:, 0], ci[:, 1], color=color, alpha=0.12, lw=0)
        ax.plot(secs, v, color=color, lw=2.2, marker="o", ms=4, label=label)
        for s, y in zip(secs, v):
            ax.annotate(f"{y:.0%}", (s, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8,
                        color=INK)
    ax.set_xticks(secs, [f"{s:g} s" for s in secs])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Length of the hum", fontsize=9, color=MUTED)
    ax.set_title("How long to hum: average singer, Basic Pitch", fontsize=10.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def sweep_figure(res: dict, path: Path) -> Path:
    rows = res["stage1_sweep_average_singer_perfect"]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ms = [r["search_ms_median"] for r in rows]
    top10 = [r["top10"] for r in rows]
    ax.plot(ms[:-1], top10[:-1], color="#1db954", lw=2.2, marker="o", ms=5, label="Voyager + alignment")
    ax.scatter(ms[-1:], top10[-1:], color="#57606a", s=40, zorder=3, label="Align against every tune")
    for k, (r, x, y) in enumerate(zip(rows, ms, top10)):
        lab = "all" if r["per_window"] is None else f"{r.get('candidates_median', r['candidates']):,}"
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(4, 6 if k % 2 else -13), fontsize=8,
                    color=MUTED)
    ax.set_xscale("log")
    ax.set_xlabel("Median search time per hum (ms, log scale; labels = candidates re-ranked)", fontsize=9,
                  color=MUTED)
    ax.set_ylabel("Right tune in the top 10", fontsize=9, color=MUTED)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    lo = min(top10)
    ax.set_ylim(max(0, lo - 0.1), min(1.0, max(top10) + 0.06))
    ax.set_title("Speed against accuracy (average singer, perfect transcription)", fontsize=10.5, color=INK,
                 loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def figures(res: dict, out: str | Path = "docs") -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("svg", "png"):
        paths.append(accuracy_figure(res, out / f"accuracy.{ext}"))
        paths.append(length_figure(res, out / f"length.{ext}"))
        if "stage1_sweep_average_singer_perfect" in res:
            paths.append(sweep_figure(res, out / f"speed.{ext}"))
    return paths
