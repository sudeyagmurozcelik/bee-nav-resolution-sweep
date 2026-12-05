"""
Paired comparison of downsampling modes (both axes, width only, height only)
against full resolution, using the seeds shared by all conditions.

    python compare_axes.py
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

DEFAULT = ["full=sweep_rot:1800", "both=sweep_rot:28",
           "width_only=sweep_axis_width:28", "height_only=sweep_axis_height:28"]


def per_image_median(p, mask=None):
    q = p if mask is None else p[mask]
    return float(q.groupby("path_idx")["angular_error_deg"].median().median())


def load_condition(folder, width):
    meta_path = os.path.join(folder, "meta.json")
    lha = json.load(open(meta_path)).get("lha_radius_m", np.inf) if os.path.isfile(meta_path) else np.inf
    out = {}
    for f in glob.glob(os.path.join(folder, f"pred_w{width}_s*.csv")):
        seed = int(re.search(r"_s(\d+)\.csv$", f).group(1))
        p = pd.read_csv(f)
        inside = p["gt_distance"] <= lha
        out[seed] = dict(all=per_image_median(p), inside=per_image_median(p, inside))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=DEFAULT)
    args = ap.parse_args()

    conds = {}
    for c in args.conditions:
        name, rest = c.split("=")
        folder, width = rest.rsplit(":", 1)
        conds[name] = load_condition(folder, int(width))
        if not conds[name]:
            raise SystemExit(f"No pred_w{width}_s*.csv files in {folder} (condition '{name}')")

    seeds = sorted(set.intersection(*[set(v) for v in conds.values()]))
    if not seeds:
        raise SystemExit("No seed is shared by all conditions.")
    print(f"Paired seeds used: {seeds}\n")

    for metric, label in (("inside", "Inside learned homing area"), ("all", "All homing images")):
        tab = pd.DataFrame({n: [conds[n][s][metric] for s in seeds] for n in conds}, index=seeds)
        tab.index.name = "seed"
        print(f"{label}: per-image median angular error (deg), one row per seed")
        print(tab.round(1).to_string())
        print("median   " + "  ".join(f"{n}={tab[n].median():.1f}" for n in tab))
        names = list(tab)
        ref = names[0]
        for n in names[1:]:
            better = int((tab[n] < tab[ref]).sum())
            print(f"  {n} better than {ref} in {better}/{len(seeds)} seeds "
                  f"(median paired gain {np.median(tab[ref] - tab[n]):.1f} deg)")
        print()
    tab_all = pd.DataFrame({n: [conds[n][s]["inside"] for s in seeds] for n in conds}, index=seeds)
    tab_all.to_csv("compare_axes.csv")
    print("Saved compare_axes.csv (inside-LHA values)")


if __name__ == "__main__":
    main()
