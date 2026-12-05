"""
Checks on a finished rotated-test sweep, without retraining: per-image error,
label-shuffle controls, rotation equivariance and error per rotation angle.

    python offline_checks.py --results sweep_rot

Writes offline_checks.csv and rotation_consistency.csv into the results folder.
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd


def ang_err_deg(a, b):
    return np.abs(np.rad2deg(np.arctan2(np.sin(a - b), np.cos(a - b))))


def circ_mad_deg(x):
    x = np.asarray(x)
    mean = np.angle(np.mean(np.exp(1j * x)))
    return float(np.median(ang_err_deg(x, mean)))


def per_image_median(p, mask=None):
    q = p if mask is None else p[mask]
    if q.empty:
        return np.nan
    return float(q.groupby("path_idx")["angular_error_deg"].median().median())


def shuffled_error(p, rng, n_repeats=20, same_rotation=True):
    """Score each image's predictions against another image's ground truth."""
    images = p["path_idx"].unique()
    gt = p.pivot_table(index="path_idx", columns="rotation_deg", values="gt_angle")
    pred = p.pivot_table(index="path_idx", columns="rotation_deg", values="pred_angle")
    gt, pred = gt.loc[images], pred.loc[images]
    vals = []
    for _ in range(n_repeats):
        perm = rng.permutation(len(images))
        while len(images) > 1 and np.any(perm == np.arange(len(images))):   # no image keeps its own label
            perm = rng.permutation(len(images))
        g = gt.values[perm]
        if not same_rotation:
            g = np.stack([rng.permutation(row) for row in g])
        err = ang_err_deg(pred.values, g)
        vals.append(np.median(np.median(err, axis=1)))
    return float(np.median(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="sweep_rot")
    args = ap.parse_args()

    meta_path = os.path.join(args.results, "meta.json")
    meta = json.load(open(meta_path)) if os.path.isfile(meta_path) else {}
    lha = meta.get("lha_radius_m", np.inf)
    rng = np.random.default_rng(0)

    rows, rot_rows = [], []
    files = sorted(glob.glob(os.path.join(args.results, "pred_w*_s*.csv")))
    if not files:
        raise SystemExit(f"No pred_w*_s*.csv files in {args.results}")
    for f in files:
        m = re.search(r"pred_w(\d+)_s(\d+)\.csv$", f)
        width, seed = int(m.group(1)), int(m.group(2))
        p = pd.read_csv(f)
        if "rotation_deg" not in p:
            p["rotation_deg"] = 0
        has_dist = p["gt_distance"].notna().all()
        inside = p["gt_distance"] <= lha if has_dist else None

        # 3b: equivariance - pred + d should be constant per image
        p["pred_plus_rot"] = p["pred_angle"] + np.deg2rad(p["rotation_deg"])
        eq = p.groupby("path_idx")["pred_plus_rot"].apply(circ_mad_deg).median()

        rows.append(dict(
            width=width, seed=seed,
            err_per_image=per_image_median(p),
            err_per_image_inside=per_image_median(p, inside) if has_dist else np.nan,
            err_per_image_outside=per_image_median(p, ~inside) if has_dist else np.nan,
            err_all_rows=float(p["angular_error_deg"].median()),
            err_shuffle_full=shuffled_error(p, rng, same_rotation=False),
            err_shuffle_same_rot=shuffled_error(p, rng, same_rotation=True),
            equivariance_mad=float(eq),
        ))
        for d, g in p.groupby("rotation_deg"):
            rot_rows.append(dict(width=width, seed=seed, rotation_deg=int(d),
                                 err_per_image=float(g.groupby("path_idx")["angular_error_deg"].median().median())))

    res = pd.DataFrame(rows).sort_values(["width", "seed"], ascending=[False, True])
    rot = pd.DataFrame(rot_rows)
    res.to_csv(os.path.join(args.results, "offline_checks.csv"), index=False)
    rot.to_csv(os.path.join(args.results, "rotation_consistency.csv"), index=False)

    pd.set_option("display.width", 140)
    cols = ["err_per_image", "err_per_image_inside", "err_shuffle_same_rot", "err_shuffle_full",
            "equivariance_mad"]
    summary = res.groupby("width")[cols].median().sort_index(ascending=False).round(1)
    summary["seed_min"] = res.groupby("width")["err_per_image"].min().round(1)
    summary["seed_max"] = res.groupby("width")["err_per_image"].max().round(1)
    summary["n_seeds"] = res.groupby("width")["seed"].nunique()
    print("\n1+2+3b. Per-image error, label-shuffle controls, equivariance (median over seeds, degrees)")
    print(summary.to_string())

    by_rot = rot.groupby(["width", "rotation_deg"])["err_per_image"].median().unstack().sort_index(ascending=False).round(1)
    by_rot["spread"] = (by_rot.max(axis=1) - by_rot.min(axis=1)).round(1)
    print("\n3a. Error by rotation angle (median over seeds, degrees) - should be roughly flat")
    print(by_rot.to_string())
    print(f"\nSaved {os.path.join(args.results, 'offline_checks.csv')} and rotation_consistency.csv")


if __name__ == "__main__":
    main()
