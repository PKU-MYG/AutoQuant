#!/usr/bin/env python3
"""Draw the figures of the beta-free ReQuant results (light and dark SVG).

    pip install matplotlib   # only this script needs it
    python scripts/experiments/plot_beta_free_results.py

Reads ``docs/assets/experiments/beta_free_results.json`` (measured window scores,
run times and solver totals), recomputes every plotted statistic with
``beta_free_analysis.py`` and writes ``<name>.svg`` and ``<name>-dark.svg`` to
``docs/assets/experiments/``. Only measured runs are drawn: nothing is interpolated
between beta values, and a run that is not in the file is left out, not estimated.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import beta_free_analysis as bfa  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

OUT = HERE.parents[1] / "docs" / "assets" / "experiments"
FONT_STACK = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  s1="#257de0", s2="#f47230", s3="#00b894"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 s1="#338ced", s2="#e76624", s3="#00a888"),
}
MODELS = ("qwen35-35b", "llama31-8b")
MARGIN_COLOR = {"m02": "s1", "m00": "s2"}
MARGIN_NAME = {"m02": "margin 0.2 (default)", "m00": "margin 0.0 (strict descent)"}
K = 1e3  # NLL differences are drawn in 10^-3 nats per token


def style(th):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 10,
        "svg.fonttype": "none", "svg.hashsalt": "autoquant-beta-free",
        "axes.facecolor": th["surface"], "figure.facecolor": th["surface"], "savefig.facecolor": th["surface"],
        "axes.edgecolor": th["axis"], "axes.labelcolor": th["ink2"], "axes.titlecolor": th["ink"],
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "xtick.color": th["axis"], "ytick.color": th["axis"], "xtick.labelcolor": th["ink2"], "ytick.labelcolor": th["ink2"],
        "axes.grid": False, "grid.color": th["grid"], "grid.linewidth": 0.75, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.75,
        "legend.frameon": False, "legend.labelcolor": th["ink2"], "legend.fontsize": 9,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })


def save(fig, out, name, theme):
    path = out / (f"{name}.svg" if theme == "light" else f"{name}-{theme}.svg")
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.15, metadata={"Date": None, "Creator": None})
    plt.close(fig)
    text = path.read_text()
    text = re.sub(r"font-family:\s*'?DejaVu Sans'?", "font-family: " + FONT_STACK, text)
    text = text.replace("'DejaVu Sans'", FONT_STACK)
    text = re.sub(r"[ \t]+$", "", text, flags=re.M)  # trailing blanks of the path data carry nothing
    path.write_text(text)
    return path


def title(fig, text, th, y=1.0):
    fig.suptitle(text, x=0.01, y=y, ha="left", color=th["ink"], fontsize=11.5, fontweight="bold")


def dot(ax, x, y, color, th, hollow=False, **kw):
    ax.plot([x], [y], "o", ms=8, mfc=th["surface"] if hollow else color, mec=color if hollow else th["surface"],
            mew=2 if hollow else 1.5, zorder=3, **kw)


def interval(ax, y, c, color, th):
    lo, hi = c["ci"]
    ax.plot([K * lo, K * hi], [y, y], "-", color=color, lw=2, zorder=2)
    dot(ax, K * c["nll_diff"], y, color, th)


def zero_line(ax, th):
    ax.axvline(0, color=th["ink2"], lw=1.5, ls=(0, (6, 4)), zorder=1)


def margin_handles(th, line=True):
    return [Line2D([], [], marker="o", ls="-" if line else "", lw=2, ms=8, color=th[MARGIN_COLOR[t]], mec=th["surface"],
                   label=MARGIN_NAME[t]) for t in ("m02", "m00")]


# --------------------------------------------------------------------------- figures
def fig_beta_sensitivity(data, res, th):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))
    for ax, model in zip(axes, MODELS):
        rows = res[model]["beta"]
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        for tag, off in (("m02", -0.012), ("m00", 0.012)):
            r = rows[tag]
            if r["complete"]:
                for b in bfa.BETAS:
                    dot(ax, bfa.BETA_VALUE[b] + off, r["test_ppl"][b], th[MARGIN_COLOR[tag]], th)
        if rows["m00"]["complete"]:
            y = rows["m00"]["test_ppl"]["beta1"]
            ax.annotate("β = 1 is bit-identical\nto the beta-free build", xy=(1.012, y), xytext=(-14, 14), textcoords="offset points",
                        ha="right", va="bottom", color=th["ink2"], fontsize=8.5,
                        arrowprops=dict(arrowstyle="-", color=th["ink2"], lw=0.75, shrinkA=0, shrinkB=5))
        ax.set_xticks([0, 0.25, 0.5, 1.0], ["0", "0.25", "0.5", "1"])
        ax.set_xlim(-0.08, 1.08)
        ax.set_xlabel("Research coefficient β (release code + research patch)")
        ax.set_title(bfa.NAMES[model], loc="left")
    axes[0].set_ylabel("Test PPL (lower is better)")
    fig.legend(handles=margin_handles(th, line=False), loc="upper left", bbox_to_anchor=(0.01, 0.985), ncol=2)
    title(fig, "WikiText-2 test perplexity at each tested β (RTN W4A16 g128 + ReQuant; markers only)", th, y=1.06)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def fig_beta_free_vs_beta(data, res, th):
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    labels, y = [], 0
    for model in MODELS:
        for tag in ("m02", "m00"):
            r = res[model]["beta"][tag]
            if not r["complete"]:
                continue
            for b in ("beta0", "beta025", "beta05"):
                interval(ax, -y, r["free_minus_beta"][b], th[MARGIN_COLOR[tag]], th)
                chosen = " (validation choice)" if r["validation"] and r["validation"]["chosen"] == b else ""
                labels.append((-y, f"{bfa.NAMES[model]} · margin {r['margin']:.1f} · vs β = {bfa.BETA_VALUE[b]:g}{chosen}"))
                y += 1
            y += 0.6
    ax.set_yticks([p for p, _ in labels], [t for _, t in labels], fontsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(True, axis="x")
    ax.set_axisbelow(True)
    zero_line(ax, th)
    ax.set_xlabel("Beta-free minus β: test NLL per token (10⁻³ nats)   ←  beta-free better  |  β better  →")
    fig.legend(handles=margin_handles(th), loc="upper left", bbox_to_anchor=(0.01, 0.985), ncol=2)
    title(fig, "Beta-free build against each tested β (simultaneous 95% intervals over three comparisons)", th, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def fig_threshold(data, res, th):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True)
    rows = [(m, t) for m in MODELS for t in ("free", "beta0", "beta025", "beta05") if t in res[m]["margin"]]
    ypos = [-i - (0.6 if m == MODELS[1] else 0) for i, (m, _) in enumerate(rows)]
    for ax, split, name in ((axes[0], "calibration", "Calibration windows (not held out)"), (axes[1], "test", "Test windows")):
        for yy, (model, t) in zip(ypos, rows):
            c = res[model]["margin"][t][split]
            if c is not None:
                interval(ax, yy, c, th["s1"], th)
        ax.grid(True, axis="x")
        ax.set_axisbelow(True)
        zero_line(ax, th)
        ax.set_title(name, loc="left", fontsize=10.5)
        ax.set_xlabel("NLL per token (10⁻³ nats)")
        ax.tick_params(axis="y", length=0)
    short = {"free": "beta-free (release)", "beta0": "β = 0", "beta025": "β = 0.25", "beta05": "β = 0.5"}
    axes[0].set_yticks(ypos, [f"{bfa.NAMES[m]} · {short[t]}" for m, t in rows], fontsize=8.5)
    title(fig, "Margin 0.0 minus margin 0.2 at a fixed target (simultaneous 95% intervals over five targets)", th, y=1.02)
    fig.text(0.01, -0.02, "Left of zero: strict descent lowers the NLL. β = 1 is omitted: identical to the beta-free build.",
             color=th["ink2"], fontsize=8.5, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    return fig


def fig_updates_vs_time(data, res, th):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    short = {"free": "beta-free", "beta0": "β = 0", "beta025": "β = 0.25", "beta05": "β = 0.5"}
    for ax, model in zip(axes, MODELS):
        scale, unit = (1e9, "billions") if model == "qwen35-35b" else (1e6, "millions")
        ax.grid(True)
        ax.set_axisbelow(True)
        for t in ("free", "beta0", "beta025", "beta05"):
            m = res[model]["margin"].get(t)
            if not m:
                continue
            pts = {tag: (m[tag]["solver"]["moves"] / scale, m[tag]["quantize_s"]) for tag in ("m02", "m00")}
            ax.annotate("", xy=pts["m00"], xytext=pts["m02"],
                        arrowprops=dict(arrowstyle="-|>", color=th["ink2"], lw=1, shrinkA=6, shrinkB=6, mutation_scale=9))
            for tag in ("m02", "m00"):
                dot(ax, *pts[tag], th[MARGIN_COLOR[tag]], th, hollow=bool(m[tag]["note"]))
            ax.annotate(short[t], xy=pts["m00"], xytext=(7, -3), textcoords="offset points", color=th["ink2"], fontsize=8)
        ax.set_xlabel(f"Accepted coordinate updates ({unit})")
        ax.set_title(bfa.NAMES[model], loc="left")
    axes[0].set_ylabel("Quantization wall time (s)")
    handles = margin_handles(th, line=False)
    handles.append(Line2D([], [], marker="o", ls="", ms=8, mfc=th["surface"], mec=th["ink2"], mew=2,
                          label="shared its GPU with another job (time inflated)"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.985), ncol=3)
    title(fig, "Accepted updates and quantization time; arrows go from margin 0.2 to margin 0.0", th, y=1.05)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


# label offsets (points) for the accuracy / cost figure, to keep direct labels apart
OFFSETS = {"free-m02": (8, 4)}


def fig_accuracy_vs_cost(data, res, th):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    for ax, model in zip(axes, MODELS):
        ax.grid(True)
        ax.set_axisbelow(True)
        pts = []
        for arm, name in (("A", "block-wide, β = 0 (earlier code)"), ("hist025", "block-wide, β = 0.25 (earlier default)")):
            r = bfa.run(data, model, arm)
            if r and "test2048" in r:
                pts.append((arm, name, r, th["s3"], False))
        r = bfa.run(data, model, "beta0-m02")
        if r:
            pts.append(("beta0-m02", "shared input, β = 0" + (" (time inflated)" if r.get("note") else ""), r, th["s1"], True))
        rows = res[model]["beta"]["m02"]
        if rows["complete"] and rows["validation"]:
            chosen = rows["validation"]["chosen"]
            pts.append(("chosen", f"β = {bfa.BETA_VALUE[chosen]:g} (validation choice)", bfa.run(data, model, f"{chosen}-m02"), th["s1"], True))
        for tag in ("m02", "m00"):
            r = bfa.run(data, model, f"free-{tag}")
            if r:
                pts.append((f"free-{tag}", f"beta-free, margin {r['margin']:.1f}", r, th[MARGIN_COLOR[tag]], False))
        for key, name, r, col, hollow in pts:
            x, y = r["quantize_wall_seconds"], bfa.ppl(r)
            dot(ax, x, y, col, th, hollow=hollow)
            ax.annotate(name, xy=(x, y), xytext=OFFSETS.get(key, (8, 0)), textcoords="offset points", color=th["ink2"],
                        fontsize=8, va="center")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + 0.55 * (hi - lo))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        notes = []
        for arm, name in (("rtn-prod", "RTN only"), ("rtn", "RTN only"), ("bf16", "BF16 original")):
            r = bfa.run(data, model, arm)
            if r and "test2048" in r and not any(n.startswith(name) for n in notes):
                t = r.get("quantize_wall_seconds")
                notes.append(f"{name}: {bfa.ppl(r):.3f}" + (f" in {t:,.0f} s" if t else "") + " (off scale)")
        if notes:
            ax.text(1.0, 1.015, "\n".join(notes), transform=ax.transAxes, ha="right", va="bottom", color=th["ink2"], fontsize=8.5)
        ax.set_xlabel("Quantization wall time (s)")
        ax.set_title(bfa.NAMES[model], loc="left")
    axes[0].set_ylabel("Test PPL (lower is better)")
    handles = [Line2D([], [], marker="o", ls="", ms=8, color=th["s1"], mec=th["surface"], label="release, margin 0.2"),
               Line2D([], [], marker="o", ls="", ms=8, color=th["s2"], mec=th["surface"], label="release, margin 0.0"),
               Line2D([], [], marker="o", ls="", ms=8, mfc=th["surface"], mec=th["s1"], mew=2, label="research β build, margin 0.2"),
               Line2D([], [], marker="o", ls="", ms=8, color=th["s3"], mec=th["surface"], label="earlier code, margin 0.2")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.985), ncol=4)
    title(fig, "Test perplexity against quantization time (one RTX 4090 per run)", th, y=1.05)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


FIGURES = {
    "beta_sensitivity": fig_beta_sensitivity,
    "beta_free_vs_beta": fig_beta_free_vs_beta,
    "acceptance_threshold": fig_threshold,
    "updates_vs_time": fig_updates_vs_time,
    "accuracy_vs_cost": fig_accuracy_vs_cost,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=bfa.DATA, help="measurement file (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=OUT, help="output directory (default: %(default)s)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = bfa.load(a.data)
    res = bfa.analyse(data)
    for theme, th in THEMES.items():
        style(th)
        for name, make in FIGURES.items():
            print(save(make(data, res, th), a.out, name, theme))


if __name__ == "__main__":
    main()
