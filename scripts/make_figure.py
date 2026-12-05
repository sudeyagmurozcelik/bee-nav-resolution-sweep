"""
Plot homing error against panorama width for a finished sweep.

    python make_figure.py --results sweep_rot

Uses offline_checks.csv (per-image error) if present, otherwise results.csv.
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.image import imread

# reference palette (light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_3 = "#8a8983"
GRID = "#e6e5e0"
SERIES = {"inside": "#2a78d6", "outside": "#eb6834", "all": "#2a78d6"}
LABELS = {"inside": "Inside learned homing area",
          "outside": "Outside learned homing area",
          "all": "All homing images"}

# Leave empty until the values are checked against a source (e.g. Land 1997, Annu. Rev. Entomol. 42:147).
# Example once verified: EYE_REFS = [(1.7, "≈ honeybee eye"), (5.0, "≈ fruit-fly eye")]
EYE_REFS = []

PLATEAU_TOL_DEG = 3     # widths whose median is within this of the best one form the "plateau"


def aggregate(df, col):
    g = df.groupby("width")[col]
    out = pd.DataFrame({"med": g.median(), "lo": g.min(), "hi": g.max(), "n": g.count()})
    return out.sort_index()


def load_metrics(results_dir):
    """Per-image metrics from offline_checks.csv if available, else row-level results.csv."""
    res = pd.read_csv(os.path.join(results_dir, "results.csv"))
    oc_path = os.path.join(results_dir, "offline_checks.csv")
    if os.path.isfile(oc_path):
        oc = pd.read_csv(oc_path).rename(columns={
            "err_per_image": "median_err",
            "err_per_image_inside": "median_err_inside",
            "err_per_image_outside": "median_err_outside"})
        for c in ("n_inside", "n_outside", "n_test"):
            if c in res:
                oc[c] = res[c].iloc[0]
        return oc, True
    return res, False


def seeds_text(df):
    n = df.groupby("width")["seed"].nunique()
    if n.nunique() == 1:
        return f"{int(n.iloc[0])} random seeds per resolution"
    parts = []
    for k in sorted(n.unique(), reverse=True):
        ws = sorted(n[n == k].index, reverse=True)
        label = " and ".join(str(w) for w in ws) + " px" if len(ws) <= 3 else "other widths"
        parts.append(f"{k} seeds at {label}")
    return "random seeds: " + ", ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="sweep_rot")
    ap.add_argument("--strip-widths", type=int, nargs="+", default=None,
                    help="resolutions to show in panel b (default: up to 4 spread over the sweep)")
    ap.add_argument("--paired", type=int, nargs=2, default=None, metavar=("W_HIGH", "W_LOW"),
                    help="widths for panel c (default: the two widths with the most seeds)")
    args = ap.parse_args()

    df, per_image = load_metrics(args.results)
    meta_path = os.path.join(args.results, "meta.json")
    meta = json.load(open(meta_path)) if os.path.isfile(meta_path) else {}
    rotated = meta.get("test_rotations", 1) > 1

    split = ("median_err_inside" in df and df["median_err_inside"].notna().any()
             and "median_err_outside" in df and df["median_err_outside"].notna().any())
    series = {"inside": "median_err_inside", "outside": "median_err_outside"} if split \
        else {"all": "median_err"}

    # paired panel: two widths sharing the most seeds
    n_seeds = df.groupby("width")["seed"].nunique()
    if args.paired:
        pair = tuple(args.paired)
    else:
        top2 = n_seeds.sort_values(ascending=False).index[:2]
        pair = (max(top2), min(top2)) if len(top2) == 2 else None
    paired = None
    if pair:
        p = df.pivot_table(index="seed", columns="width", values="median_err")
        if pair[0] in p and pair[1] in p:
            p = p[[pair[0], pair[1]]].dropna()
            if len(p) >= 3:
                paired = p

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.edgecolor": INK_3, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    fig = plt.figure(figsize=(10, 8.6), facecolor=SURFACE)
    gs = gridspec.GridSpec(2, 1, height_ratios=[3.2, 2.1], hspace=0.42)

    # ---------------- panel a ----------------
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(SURFACE)
    ax.set_xscale("log", base=2)
    widths_all = np.array(sorted(df["width"].unique()))

    ax.axhline(90, color=INK_3, lw=1.2, ls=(0, (4, 3)), zorder=1)
    chance = ("image-blind predictor under rotated evaluation: 90°" if rotated
              else "chance level (random direction): 90°")
    ax.text(widths_all.min(), 92, chance, color=INK_2, fontsize=9, va="bottom", ha="left")

    for key, col in series.items():
        a = aggregate(df, col)
        c = SERIES[key]
        minor = key == "outside"          # few images: drawn lighter so it does not dominate
        if (a["n"] > 1).any():
            ax.fill_between(a.index, a["lo"], a["hi"], color=c, alpha=0.07 if minor else 0.15,
                            lw=0, zorder=2)
        n_col = {"inside": "n_inside", "outside": "n_outside", "all": "n_test"}[key]
        n_pts = f" (n = {int(df[n_col].iloc[0])} images)" if n_col in df else ""
        ax.plot(a.index, a["med"], color=c, lw=1.4 if minor else 2, ls="--" if minor else "-",
                zorder=3, label=LABELS[key] + n_pts, alpha=0.8 if minor else 1,
                marker="o", ms=6 if minor else 8, mfc=c, mec=SURFACE, mew=1.5 if minor else 2)
        ax.text(a.index.max() * 1.08, a["med"].iloc[-1], LABELS[key].replace(" learned homing area", ""),
                color=INK, fontsize=9, va="center", ha="left")

    # annotate the plateau of best widths and, if present, the rise at the lowest width
    head_key = list(series)[0]
    head = aggregate(df, series[head_key])
    who = LABELS[head_key].split(" learned")[0]
    w_min = head.index.min()
    best = head["med"].min()
    plateau = head[(head["med"] <= best + PLATEAU_TOL_DEG) & (head.index > w_min)].index
    full = head["med"].iloc[-1]
    if len(plateau):
        lo_w, hi_w = int(min(plateau)), int(max(plateau))
        span = f"{lo_w}–{hi_w} px" if lo_w != hi_w else f"{lo_w} px"
        vals = head.loc[plateau, "med"]
        ax.annotate(f"{who}: {span} give {vals.min():.1f}–{vals.max():.1f}°\n"
                    f"vs {full:.1f}° at full resolution",
                    xy=(np.sqrt(lo_w * hi_w), vals.max() + 2), xytext=(hi_w * 1.7, 58),
                    color=INK, fontsize=9, ha="left", va="bottom",
                    arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1))
    if head.loc[w_min, "med"] > 1.3 * best:
        ax.annotate(f"error rises again at {w_min} px\n(median {head.loc[w_min, 'med']:.1f}°)",
                    xy=(w_min, head.loc[w_min, "med"]), xytext=(w_min * 1.25, 68),
                    color=INK, fontsize=9, ha="left", va="bottom",
                    arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1))

    ax.set_xlim(widths_all.min() / 1.4, widths_all.max() * 1.9)
    ax.set_ylim(0, 115)
    ax.set_xticks(widths_all)
    ax.set_xticklabels([str(w) for w in widths_all])
    ax.minorticks_off()
    ax.set_xlabel("Panorama width in pixels (isotropic downsampling: height scaled proportionally)")
    ylab = "Median absolute angular error (°)"
    ax.set_ylabel(ylab)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if len(series) > 1:
        ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK)

    def _flip(v):
        with np.errstate(divide="ignore"):
            return 360 / np.asarray(v, float)
    top = ax.secondary_xaxis("top", functions=(_flip, _flip))
    top.set_xlabel("Angular resolution (° per pixel)", color=INK_2)
    top.set_xticks([0.2, 0.5, 1, 2, 5, 10, 25])
    top.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "25"])
    for deg, name in EYE_REFS:
        w = 360 / deg
        if widths_all.min() / 1.4 < w < widths_all.max() * 1.9:
            ax.axvline(w, color=INK_3, lw=0.8, ls=":", zorder=0)
            ax.text(w * 1.04, 108, name, color=INK_2, fontsize=8.5, va="top", ha="left")

    lines = []
    if meta:
        lines.append(f"{meta.get('n_params', '?')}-parameter network · {meta.get('n_train', '?')} learning-flight "
                     f"images · {meta.get('n_test', '?')} homing images · {seeds_text(df)}")
        detail = []
        if rotated:
            detail.append(f"each test view evaluated at {meta['test_rotations']} virtual yaw rotations")
        if per_image:
            detail.append("error summarised per image before the median")
        detail.append("band = min–max over seeds")
        lines.append("; ".join(detail))
    ax.text(0, 1.30, "a   Effect of panoramic image resolution on homing-direction accuracy",
            transform=ax.transAxes, color=INK, fontsize=12, fontweight="bold")
    if lines:
        ax.text(0, 1.19, "\n".join(lines), transform=ax.transAxes, color=INK_2, fontsize=8.5)

    # ---------------- bottom row: panel b (and c) ----------------
    if paired is not None:
        bottom = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[2.3, 1], wspace=0.28)
        strip_spec, pair_spec = bottom[0], bottom[1]
    else:
        strip_spec, pair_spec = gs[1], None

    samples = sorted(int(f[len("sample_w"):-4]) for f in os.listdir(args.results)
                     if f.startswith("sample_w") and f.endswith(".png"))
    samples = [w for w in samples if w in set(widths_all)] or samples
    if args.strip_widths:
        strip = [w for w in args.strip_widths if w in samples]
    else:
        strip = sorted(samples, reverse=True)
        if len(strip) > 4:
            idx = np.unique(np.round(np.linspace(0, len(strip) - 1, 4)).astype(int))
            strip = [strip[i] for i in idx]
    if strip:
        inner = gridspec.GridSpecFromSubplotSpec(len(strip), 1, subplot_spec=strip_spec, hspace=0.35)
        for i, w in enumerate(strip):
            axi = fig.add_subplot(inner[i])
            axi.imshow(imread(os.path.join(args.results, f"sample_w{w}.png")), aspect="auto")
            axi.set_xticks([]); axi.set_yticks([])
            for s in axi.spines.values():
                s.set_visible(False)
            axi.text(-0.01, 0.5, f"{w} px\n{360 / w:.1f}°/px", transform=axi.transAxes,
                     ha="right", va="center", fontsize=9, color=INK_2)
            if i == 0:
                axi.set_title("b   The same homing-flight view at the tested resolutions", loc="left",
                              color=INK, fontsize=12, fontweight="bold", pad=8)

    if pair_spec is not None:
        axc = fig.add_subplot(pair_spec)
        axc.set_facecolor(SURFACE)
        hi_w, lo_w = pair
        for _, r in paired.iterrows():
            axc.plot([0, 1], [r[hi_w], r[lo_w]], color=INK_3, lw=1, alpha=0.8, zorder=2)
        for x, w in ((0, hi_w), (1, lo_w)):
            axc.scatter([x] * len(paired), paired[w], s=18, color=SERIES["all"], zorder=3,
                        edgecolor=SURFACE, linewidth=0.8)
            axc.plot([x - 0.18, x + 0.18], [paired[w].median()] * 2, color=INK, lw=2.5, zorder=4)
        better = int((paired[lo_w] < paired[hi_w]).sum())
        axc.set_xticks([0, 1])
        axc.set_xticklabels([f"{hi_w} px", f"{lo_w} px"])
        axc.set_xlim(-0.45, 1.45)
        ymax = max(paired.max().max() * 1.35, 30)
        axc.set_ylim(0, ymax)
        axc.set_ylabel("Median abs. angular error (°)", fontsize=9)
        axc.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            axc.spines[s].set_visible(False)
        axc.set_title("c   Same seed, two resolutions", loc="left", color=INK, fontsize=12,
                      fontweight="bold", pad=8)
        axc.text(0.56, 0.99, f"{lo_w} px better in {better}/{len(paired)} seeds\n"
                            f"(all homing images; bar = median)",
                 transform=axc.transAxes, ha="center", va="top", fontsize=8.5, color=INK_2)

    fig.subplots_adjust(left=0.10, right=0.86, top=0.84, bottom=0.05)
    for ext in ("png", "pdf"):
        out = os.path.join(args.results, f"figure_resolution_frontier.{ext}")
        fig.savefig(out, dpi=200, facecolor=SURFACE)
    print("Saved", os.path.join(args.results, "figure_resolution_frontier.png"))


if __name__ == "__main__":
    main()
