"""Plot the training curves and the benchmark results of the runs (PNG).

    <run>/plots/train.png    losses of every level, SIGReg, z std and lr per epoch   (train.py, after each epoch)
    <run>/plots/bench.png    success rate of each benchmark of the run              (benchmark.py, after each benchmark)
    <root>/plots/bench.png   success rate of every run x every benchmark            (benchmark.py, from <root>/results.csv)
    <root>/plots/paper_*     figures of the paper, over the training seeds          (benchmark.py, from <root>/results.csv)
        paper_main.{png,pdf}        Short and Long-200: LeWAM, LeHWAM 2 levels, LeHWAM 3 levels, every inference mode
        paper_ablations.{png,pdf}   Long-200: the variants of the paper (Table 6), one panel per inference mode
        paper_summary.csv           the plotted numbers: mean, std and the value of each seed (Tables 7 and 8)
        One set per protocol of results.csv. all episodes + best.pt has no suffix, the others get _<episodes>_<ckpt>
        (paper_main_val_latest.png: held-out episodes, latest.pt).

Usage:
    python scripts/plot.py                              # every run in checkpoints/ + checkpoints/results.csv
    python scripts/plot.py checkpoints/lehwam_3lvl      # one run (+ its benchmarks in checkpoints/results.csv)
    python scripts/plot.py checkpoints/results.csv      # the benchmark and paper figures only (no torch needed)

Colors: 3 categorical colors (train / eval, and the 3 models of the paper), a blue sequential ramp (heatmap), neutral
colors for text, grid and axes.
"""

import csv
import os
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display on the GPU machines
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import LogFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parents[1]

SLOT1, SLOT2 = "#2a78d6", "#eb6834"   # train, eval. The bars are one series, so they use SLOT1.
SLOT3 = "#00b894"                     # 3rd model of the paper figures (SLOT1-3: CVD and normal-vision checked, all pairs)
WHITE = "#ffffff"                     # background of the paper figures (white page)
# neutral colors: background, text, secondary text, muted text, grid, axes, empty heatmap cell
SURFACE, INK, INK2, MUTED, GRID, AXIS, EMPTY = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#f0efec"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # sequential ramp, light to dark
COLLAPSE_ZSTD = 0.005  # z std collapse threshold, same as train.py


class PlainLogFormatter(LogFormatter):
    """Log-axis labels as 0.6, not 6e-01. LogFormatter still selects which ticks get a label."""
    def _num_to_string(self, x, vmin, vmax):
        return f"{x:g}"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "font.size": 9, "font.family": "sans-serif", "lines.linewidth": 1.5, "legend.frameon": False,
})


# ------------------------------------------------ Utils ------------------------------------------------


def _save(fig, out, dpi=130, pdf=False):
    """Write to a temp file, then rename it. A reader (or a run killed during the plot) never sees a half-written PNG.

    pdf: also write <out>.pdf (vector, for the paper).
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for path in [out] + ([out.with_suffix(".pdf")] if pdf else []):
        tmp = path.with_name(path.stem + ".tmp" + path.suffix)
        fig.savefig(tmp, dpi=dpi, bbox_inches="tight")
        os.replace(tmp, path)
    plt.close(fig)


def _per_epoch(values, sizes):
    """Average logs[key] of train.py over the batches of each epoch, weighted by batch size.

    epochs x batches x (scalar | list) -> (n_epochs, k). Missing values are NaN.
    """
    rows = []
    for v, n in zip(values, sizes):
        rows.append(np.average(np.asarray(v, dtype=float).reshape(len(v), -1), axis=0, weights=n[:len(v)]) if len(v) else None)
    k = max((len(r) for r in rows if r is not None), default=1)
    out = np.full((len(rows), k), np.nan)
    for i, r in enumerate(rows):
        if r is not None:
            out[i, :len(r)] = r
    return out


# ------------------------------------------------ Training ------------------------------------------------


def plot_train(logs, out, title="", Ks=None):
    """Plot the train and eval curves per epoch.

    Args:
        logs: logs of train.py (latest.pt["logs"]).
        out: output PNG path.
        title: figure title.
        Ks: step of each level, shown in the panel titles.

    Layout:
        - top row: total loss, best.pt criterion (sum of the eval MSE of every level, as in train.py), lr
        - one row per level: next-state MSE, flow MSE (actions at level 0, sub-goals above), SIGReg, z std

    Order of the logged values:
        - MSE (from leHWAM.forward): [l0 state, l0 action, top state, top flow, top-1 state, top-1 flow, ...]
        - SIGReg, z std: [level 0, ..., level n]. Older logs have the SIGReg sum and the z std of level 0 only.
    """
    t_mse, e_mse = _per_epoch(logs["t_mse"], logs["t_n"]), _per_epoch(logs["e_mse"], logs["e_n"])
    t_sig, e_sig = _per_epoch(logs["t_sigreg"], logs["t_n"]), _per_epoch(logs["e_sigreg"], logs["e_n"])
    t_z, e_z = _per_epoch(logs["t_zstd"], logs["t_n"]), _per_epoch(logs["e_zstd"], logs["e_n"])
    n = (t_mse.shape[1] - 2) // 2   # number of levels above LeWAM
    Ks = list(Ks) if Ks is not None else []
    k_of = lambda L: f" (K={Ks[L]})" if L < len(Ks) else ""
    lr = np.array([v[0] if len(v) else np.nan for v in logs["lr"]], dtype=float)

    # name -> (title, train, eval, log scale)
    panels = {
        "total": ("total loss", _per_epoch(logs["t_loss"], logs["t_n"])[:, 0], _per_epoch(logs["e_loss"], logs["e_n"])[:, 0], True),
        "crit": ("sum of the MSE of every level (eval selects best.pt)", t_mse.sum(1), e_mse.sum(1), True),
        "lr": ("learning rate", lr, None, False),
    }
    for L in range(n + 1):
        j = 0 if L == 0 else 2 + 2 * (n - L)
        panels[f"state{L}"] = (f"level {L} · next state MSE{k_of(L)}", t_mse[:, j], e_mse[:, j], True)
        panels[f"flow{L}"] = (f"level {L} · {'action' if L == 0 else 'sub-goal'} flow MSE", t_mse[:, j + 1], e_mse[:, j + 1], True)
        if t_sig.shape[1] == n + 1:
            panels[f"sig{L}"] = (f"level {L} · SIGReg", t_sig[:, L], e_sig[:, L], True)
        elif L == 0:
            panels["sig0"] = ("SIGReg, sum over the levels", t_sig.sum(1), e_sig.sum(1), True)
        if L < t_z.shape[1]:
            panels[f"z{L}"] = (f"level {L} · z std (collapse < {COLLAPSE_ZSTD})", t_z[:, L], e_z[:, L], False)

    mosaic = [["total"] * 4 + ["crit"] * 4 + ["lr"] * 4]
    mosaic += [[f"state{L}"] * 3 + [f"flow{L}"] * 3 + [f"sig{L}"] * 3 + [f"z{L}"] * 3 for L in range(n + 1)]
    fig, axes = plt.subplot_mosaic(mosaic, figsize=(15, 2.3 * (n + 2) + 0.6), sharex=True, layout="constrained")

    epochs = np.arange(len(t_mse))
    marker = "o" if len(epochs) < 3 else None # show markers: a line needs at least 2 points
    for key, ax in axes.items():
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if key not in panels: # not in older logs
            ax.text(0.5, 0.5, "not logged in this run", transform=ax.transAxes, ha="center", va="center", color=MUTED)
            ax.set_yticks([])
            ax.grid(False)
            continue
        name, tr, ev, log = panels[key]
        ax.plot(epochs, tr, color=SLOT1, label="train", marker=marker, ms=3)
        if ev is not None:
            ax.plot(epochs, ev, color=SLOT2, label="eval", marker=marker, ms=3)
        vals = np.concatenate([tr, ev if ev is not None else []])
        vals = vals[np.isfinite(vals)]
        if log and len(vals) and vals.min() > 0:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(PlainLogFormatter())
            ax.yaxis.set_minor_formatter(PlainLogFormatter(labelOnlyBase=False))
        if key.startswith("z"):
            ax.axhline(COLLAPSE_ZSTD, color=MUTED, linewidth=0.8, linestyle="--") # collapse threshold
        ax.set_title(name)

    axes["lr"].ticklabel_format(axis="y", style="sci", scilimits=(0, 0)) # lr in scientific notation (e.g. x 1e-4)
    # Mark best.pt: the lowest eval criterion, as in train.py
    crit = panels["crit"][2]
    if np.isfinite(crit).any():
        b = int(np.nanargmin(crit))
        left = b <= (len(epochs) - 1) / 2 # put the label toward the middle of the panel
        axes["crit"].plot(b, crit[b], "o", color=SLOT2, ms=6, mec=SURFACE, mew=1.5, zorder=3)
        axes["crit"].annotate(f"best.pt, epoch {b}", (b, crit[b]), xytext=(6 if left else -6, 8), textcoords="offset points",
                              ha="left" if left else "right", va="bottom", color=INK2, fontsize=8)
    for key in mosaic[-1][::3]:
        axes[key].set_xlabel("epoch")
    handles, labels = axes["total"].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=2)
    fig.suptitle(f"{title} · {len(epochs)} epochs".strip(" ·"), x=0.01, ha="left", color=INK, fontsize=12)
    _save(fig, out)


def plot_run(run_dir):
    """Redraw <run>/plots/train.png from <run>/latest.pt."""
    import torch
    run_dir = Path(run_dir)
    s = torch.load(run_dir / "latest.pt", map_location="cpu")
    Ks = s.get("Ks")
    plot_train(s["logs"], run_dir / "plots" / "train.png", f"{run_dir.name} · Ks {Ks}", Ks)


# ------------------------------------------------ Benchmarks ------------------------------------------------


def read_results(csv_path):
    """Read results.csv (written by benchmark.py). Keep the last row of each (run, bench).

    So a redone benchmark replaces the old one.
    """
    with open(csv_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if None not in r.values()] # skip a line that another process is writing
    last = {}
    for r in rows:
        last[(r["run"], r["bench"])] = r # each key keeps the position of its first row
    return list(last.values())


def _ci95(rows):
    """Half-width of the 95% interval of each success rate, in %.

    Normal approximation of the binomial on num_eval episodes.
    """
    p = np.array([float(r["success_rate"]) for r in rows]) / 100
    n = np.array([int(r["num_eval"]) for r in rows])
    return 100 * 1.96 * np.sqrt(p * (1 - p) / n)


def plot_bench_run(rows, out, title=""):
    """Plot the success rate of each benchmark of one run. One panel per protocol (goal distance, start type)."""
    groups = {}
    for r in rows:
        groups.setdefault((int(r["goal_offset_steps"]), r["random_start"] == "True"), []).append(r)
    h = max(len(g) for g in groups.values())
    fig, axes = plt.subplots(1, len(groups), figsize=(4.6 * len(groups), 0.42 * h + 1.3), squeeze=False, layout="constrained")
    for ax, ((goal, random_start), g) in zip(axes[0], groups.items()):
        y = -np.arange(len(g))
        sr, ci = np.array([float(r["success_rate"]) for r in g]), _ci95(g)
        xerr = [np.minimum(ci, sr), np.minimum(ci, 100 - sr)] # clip the interval to [0, 100] %
        ax.barh(y, sr, height=0.6, color=SLOT1, xerr=xerr, error_kw=dict(ecolor=INK2, elinewidth=1, capsize=3))
        for yi, s, c in zip(y, sr, ci):
            ax.text(min(s + c, 100) + 2, yi, f"{s:.0f}%", va="center", color=INK, fontsize=9)
        ax.set_yticks(y, [r["bench"] for r in g])
        ax.set_ylim(y.min() - 0.6, 0.6)
        ax.set_xlim(0, 112)
        ax.set_xticks(range(0, 101, 20))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"goal {goal} steps later, {'random start' if random_start else 'start of the episode'}")
        ax.set_xlabel(f"success rate (%), bar = 95% interval ({g[0]['num_eval']} episodes)")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    _save(fig, out)


def plot_bench_all(rows, out):
    """Plot the success rate of every run x every benchmark as a heatmap.

    Runs are sorted by name. Benchmarks keep the order of results.csv.
    """
    runs = sorted({r["run"] for r in rows})
    benches = list(dict.fromkeys(r["bench"] for r in rows))
    M = np.full((len(runs), len(benches)), np.nan)
    for r in rows:
        M[runs.index(r["run"]), benches.index(r["bench"])] = float(r["success_rate"])

    fig, ax = plt.subplots(figsize=(1.1 * len(benches) + 3.2, 0.42 * len(runs) + 1.6), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    cmap.set_bad(EMPTY)
    mesh = ax.pcolormesh(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=100, edgecolors=SURFACE, linewidth=2)
    for i in range(len(runs)):
        for j in range(len(benches)):
            v = M[i, j]
            ax.text(j + 0.5, i + 0.5, "–" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color=MUTED if np.isnan(v) else ("#ffffff" if v > 60 else INK))
    ax.set_xticks(np.arange(len(benches)) + 0.5, benches, rotation=30, ha="left")
    ax.set_yticks(np.arange(len(runs)) + 0.5, runs)
    ax.xaxis.tick_top()
    ax.invert_yaxis()
    ax.grid(False)
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("success rate (%)", color=INK2)
    cbar.outline.set_visible(False)
    ax.set_title("success rate (%), last result of each benchmark", pad=12)
    _save(fig, out)


# ------------------------------------------------ Paper figures ------------------------------------------------


# models of the main figure, in the order of their bars
PAPER_MODELS = [("lewam_1lvl", "LeWAM (1 level)"),
                ("lehwam_2lvl", "LeHWAM, 2 levels"),
                ("lehwam_3lvl", "LeHWAM, 3 levels")]
# inference modes (benchmarks of scripts/train_all.sh). A mode with no result for any of the configs of a figure is not drawn.
PAPER_SHORT = [("short_dp", "DP"), ("short_pdp", "PDP"), ("short_gb", "GB"), ("short_bok", "BoK")]
PAPER_LONG = [("long200_dp", "DP"), ("long200_pdp", "PDP"), ("long200_gb", "GB-25"), ("long200_gb5", "GB-5"),
              ("long200_bok5", "BoK-5")]
# variants of the ablation figure, top to bottom
PAPER_ABLATIONS = [("lehwam_3lvl", "3 levels, K = (5, 25, 125)"),
                   ("lehwam_3lvl_detach", "3 levels, z_below detached"),
                   ("lehwam_3lvl_x4", "3 levels, K = (5, 20, 80)"),
                   ("lehwam_2lvl", "2 levels, K = (5, 25)"),
                   ("lehwam_2lvl_k50", "2 levels, K = (5, 50)")]
PAPER_ABL_MODES = PAPER_LONG
MODES_NOTE = ("DP: direct policy, PDP: persistent direct policy, GB: gradient-based planning, BoK: best-of-K\n"
              "(GB-n, BoK-n: n actions executed per replan).")
EPISODES_TEXT = {"all": "all the episodes of the file (about 90 % seen in training, LeWAM protocol)",
                 "val": "held-out episodes only (never seen in training)",
                 "train": "training episodes only"}


def _config_seed(run):
    """lehwam_3lvl_s0 -> (lehwam_3lvl, 0). The run without suffix is seed 42, the 1st seed of scripts/train_all.sh."""
    m = re.fullmatch(r"(.+?)_s(\d+)", run)
    return (m.group(1), int(m.group(2))) if m else (run, 42)


def _protocol(r):
    """(episodes, ckpt) of a row of results.csv. A csv without the episodes column is older: all episodes."""
    return r.get("episodes") or "all", r["ckpt"]


def _by_seed(rows):
    """Group the rows of one protocol by config and benchmark.

    Returns:
        res: {(config, bench): {seed: success rate}}. bench loses its val_ prefix and _latest suffix (train_all.sh tags).
        n_eval: {bench: number of episodes}.
    """
    res, n_eval = {}, {}
    for r in rows:
        config, seed = _config_seed(r["run"])
        bench = re.sub(r"^val_|_latest$", "", r["bench"])
        res.setdefault((config, bench), {})[seed] = float(r["success_rate"])
        n_eval[bench] = int(r["num_eval"])
    return res, n_eval


def _stats(values):
    """Mean and std (ddof 1, 0 for one seed) of a {seed: value} dict."""
    v = np.array(list(values.values()))
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def _seed_dots(ax, x, values, horizontal=False, spread=0.0):
    """One dot per seed, spread around x, in the order of the seeds."""
    seeds = sorted(values)
    offs = np.linspace(-spread, spread, len(seeds)) if len(seeds) > 1 else [0.0]
    for o, s in zip(offs, seeds):
        xy = (values[s], x + o) if horizontal else (x + o, values[s])
        ax.plot(*xy, "o", ms=3.2, color=INK, mec=WHITE, mew=0.6, zorder=4)


def _std_line(ax, x, mean, std, horizontal=False):
    """+- 1 std over the seeds, clipped to [0, 100] %."""
    if std > 0:
        (ax.hlines if horizontal else ax.vlines)(x, max(mean - std, 0), min(mean + std, 100), color=INK2, lw=1, zorder=3)


def _with_results(res, benches, configs):
    """The benches that have a result for at least one of the configs (all of them if none has: keeps the layout)."""
    return [b for b in benches if any(res.get((c, b[0])) for c, _ in configs)] or benches


def _n_episodes(n_eval, benches):
    """'200 episodes', '50 / 200 episodes', or 'no result yet' if none of the benches has run."""
    n = sorted({n_eval[b] for b, _ in benches if b in n_eval})
    return f"{' / '.join(map(str, n))} episodes" if n else "no result yet"


def plot_paper_main(res, n_eval, subtitle, out):
    """Success rate of LeWAM, LeHWAM 2 levels and LeHWAM 3 levels in each inference mode, Short and Long-200.

    Bar: mean over the training seeds. Dot: one seed. Line: +- 1 std.
    """
    panels = [("Short · goal 25 steps later, random start", _with_results(res, PAPER_SHORT, PAPER_MODELS)),
              ("Long-200 · goal 200 steps later, start of the episode", _with_results(res, PAPER_LONG, PAPER_MODELS))]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": [len(b) for _, b in panels]})
    colors, w = [SLOT1, SLOT2, SLOT3], 0.26
    for ax, (title, benches) in zip(axes, panels):
        for j, (config, _) in enumerate(PAPER_MODELS):
            for i, (bench, _) in enumerate(benches):
                vals = res.get((config, bench))
                if not vals:
                    continue
                x = i + (j - 1) * w
                mean, std = _stats(vals)
                ax.bar(x, mean, w, color=colors[j], edgecolor=WHITE, linewidth=1.2, zorder=2)
                _std_line(ax, x, mean, std)
                _seed_dots(ax, x, vals, spread=w * 0.22)
        ax.set_title(f"{title}\n{_n_episodes(n_eval, benches)}", fontsize=8.5)
        ax.set_xticks(range(len(benches)), [label for _, label in benches], fontsize=8)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.6, len(benches) - 0.4)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("success rate (%)")

    n_seeds = {c: max((len(v) for (cc, _), v in res.items() if cc == c), default=0) for c, _ in PAPER_MODELS}
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    labels = [f"{label} · {n_seeds[c]} seeds" for c, label in PAPER_MODELS]
    handles.append(plt.Line2D([], [], marker="o", ls="", ms=3.2, color=INK, mec=WHITE))
    labels.append("one training seed")
    fig.legend(handles, labels, loc="outside upper left", ncol=4, fontsize=7.5, handlelength=1.2, columnspacing=1.2)
    fig.text(0.0, -0.01, f"{subtitle}\nBar: mean over training seeds, line: ± 1 std. {MODES_NOTE}\n"
             "For LeWAM, PDP is DP (no level above to hold a subgoal).", fontsize=6.8, color=MUTED, va="top")
    _save(fig, out, dpi=220, pdf=True)


def plot_paper_ablations(res, n_eval, subtitle, out):
    """Long-200 success rate of each variant, one panel per inference mode. Dashed line: LeWAM mean."""
    modes = _with_results(res, PAPER_ABL_MODES, PAPER_ABLATIONS)
    fig, axes = plt.subplots(1, len(modes), figsize=(7.2, 2.7), sharey=True, layout="constrained", squeeze=False)
    axes = axes[0]
    y = -np.arange(len(PAPER_ABLATIONS))
    for ax, (bench, label) in zip(axes, modes):
        for k, (config, _) in enumerate(PAPER_ABLATIONS):
            vals = res.get((config, bench))
            if not vals:
                continue
            mean, std = _stats(vals)
            ax.barh(y[k], mean, 0.55, color=SLOT1, edgecolor=WHITE, linewidth=1.2, zorder=2)
            _std_line(ax, y[k], mean, std, horizontal=True)
            _seed_dots(ax, y[k], vals, horizontal=True, spread=0.12)
        if base := res.get(("lewam_1lvl", bench)): # LeWAM reference
            m = _stats(base)[0]
            ax.axvline(m, color=INK2, lw=1, ls=(0, (3, 2)), zorder=3)
            ax.annotate(f"LeWAM {m:.0f}%", (m, y[-1] - 0.45), xytext=(3, 0), textcoords="offset points",
                        fontsize=7, color=INK2, va="center")
        ax.set_title(label, fontsize=8.5)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 50))
        ax.set_xticks([25, 75], minor=True)          # grid lines without labels: the narrow panels have no room for them
        ax.set_xlabel("success rate (%)", fontsize=8)
        ax.grid(axis="x", which="both")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", which="minor", length=0)
    n_max = max((len(v) for v in res.values()), default=0) # seeds of the most complete config
    names = []
    for config, name in PAPER_ABLATIONS:
        n = max((len(res.get((config, b), {})) for b, _ in modes), default=0)
        names.append(f"{name}\n" + (f"{n} of {n_max} seeds" if n < n_max else f"{n} seeds"))
    axes[0].set_yticks(y, names, fontsize=8)
    axes[0].set_ylim(y[-1] - 0.8, 0.5)
    fig.suptitle(f"Long-200 ablations · goal 200 steps later, start of the episode · "
                 f"{_n_episodes(n_eval, modes)}", x=0.0, ha="left", fontsize=9, color=INK)
    fig.text(0.0, -0.02, f"{subtitle}\nBar: mean over training seeds, line: ± 1 std, dot: one seed. Dashed: LeWAM mean.\n"
             f"{MODES_NOTE}", fontsize=6.8, color=MUTED, va="top")
    _save(fig, out, dpi=220, pdf=True)


def write_paper_summary(res, n_eval, out, episodes, ckpt):
    """The numbers of the paper figures, one line per (config, bench): their table view."""
    out = Path(out)
    tmp = out.with_name(out.stem + ".tmp.csv")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "bench", "episodes", "ckpt", "num_eval", "n_seeds", "mean", "std", "per_seed"])
        for (config, bench), vals in sorted(res.items()):
            mean, std = _stats(vals)
            w.writerow([config, bench, episodes, ckpt, n_eval.get(bench, ""), len(vals), f"{mean:.1f}", f"{std:.1f}",
                        " ".join(f"s{s}:{v:g}" for s, v in sorted(vals.items()))])
    os.replace(tmp, out)


def plot_paper(rows, out_dir):
    """Draw the paper figures and their summary csv for each protocol (episodes, ckpt) of the rows of results.csv."""
    data = "/".join(sorted({r["data"] for r in rows}))
    for episodes, ckpt in dict.fromkeys(_protocol(r) for r in rows):
        res, n_eval = _by_seed([r for r in rows if _protocol(r) == (episodes, ckpt)])
        subtitle = f"{data} · {EPISODES_TEXT.get(episodes, episodes)} · {ckpt}.pt"
        tag = "" if (episodes, ckpt) == ("all", "best") else f"_{episodes}_{ckpt}"
        with plt.rc_context({"figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE}):
            plot_paper_main(res, n_eval, subtitle, Path(out_dir) / f"paper_main{tag}.png")
            plot_paper_ablations(res, n_eval, subtitle, Path(out_dir) / f"paper_ablations{tag}.png")
        write_paper_summary(res, n_eval, Path(out_dir) / f"paper_summary{tag}.csv", episodes, ckpt)


def plot_benches(csv_path):
    """Redraw <root>/plots/bench.png, the paper figures <root>/plots/paper_*, and <root>/<run>/plots/bench.png for each
    run of <root>/results.csv that has a dir."""
    csv_path = Path(csv_path)
    rows = read_results(csv_path)
    if not rows:
        return
    plot_bench_all(rows, csv_path.parent / "plots" / "bench.png")
    plot_paper(rows, csv_path.parent / "plots")
    for run in dict.fromkeys(r["run"] for r in rows):
        if (csv_path.parent / run).is_dir():
            plot_bench_run([r for r in rows if r["run"] == run], csv_path.parent / run / "plots" / "bench.png", run)


# ------------------------------------------------ Main ------------------------------------------------


if __name__ == "__main__":
    target = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else ROOT / "checkpoints"
    if target.suffix == ".csv": # benchmarks and paper figures only
        plot_benches(target)
        print(f"[plot] benchmarks and paper figures of {target} in {target.parent / 'plots'}")
        sys.exit()
    one_run = (target / "latest.pt").exists()
    runs = [target] if one_run else sorted(d for d in target.iterdir() if (d / "latest.pt").exists())
    for d in runs:
        plot_run(d)
        print(f"[plot] {d / 'plots' / 'train.png'}")
    csv_path = (target.parent if one_run else target) / "results.csv"
    if csv_path.exists():
        plot_benches(csv_path)
        print(f"[plot] benchmarks of {csv_path}")
