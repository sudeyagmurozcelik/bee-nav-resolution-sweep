"""
Check that our ground-truth home direction matches the one stored by the authors
in the homing data.csv.

    python check_reference.py data/test/cyberzoo_rich_homing_synced/data.csv
"""

import sys

import numpy as np
import pandas as pd

from generate_label import get_home_direction, deg_to_unit_vector, get_relative_home_direction


def angle_diff_deg(a, b):
    """Absolute angular difference in degrees between two angles given in radians."""
    return np.abs(np.rad2deg(np.arctan2(np.sin(a - b), np.cos(a - b))))


def our_ground_truth(row):
    """Same computation as ground_truth() in resolution_sweep.py (mocap mode)."""
    rel = get_relative_home_direction(
        deg_to_unit_vector(get_home_direction(row["pos_x_mocap"], row["pos_y_mocap"])),
        np.rad2deg(row["heading_mocap"]) % 360)
    return np.arctan2(rel[1], rel[0])


def main():
    df = pd.read_csv(sys.argv[1])
    output_cols = [c for c in df.columns if c.endswith("_output")]
    out_col = output_cols[0] if output_cols else None

    print(f"Rows: {len(df)}")
    print("\nValue ranges (to spot degree/radian mix-ups):")
    for col in ["heading_mocap", "heading_mocap_deg", "ground_truth_angle", out_col, "angular_error"]:
        if col and col in df.columns:
            s = df[col]
            print(f"  {col[:45]:45s} min {s.min():9.3f}   max {s.max():9.3f}   NaN {s.isna().sum()}")

    df["our_gt"] = df.apply(our_ground_truth, axis=1)

    print("\nChecks:")
    if "ground_truth_angle" in df.columns:
        d = angle_diff_deg(df["our_gt"], df["ground_truth_angle"])
        print(f"  1. Our ground truth vs authors' ground truth, median difference: {d.median():6.2f} deg  (expect ~0)")
    if out_col:
        e_ours = angle_diff_deg(df[out_col], df["our_gt"])
        print(f"  2. Authors' network measured against OUR ground truth, median error: {e_ours.median():6.2f} deg")
        if "ground_truth_angle" in df.columns:
            e_theirs = angle_diff_deg(df[out_col], df["ground_truth_angle"])
            print(f"     Authors' network measured against THEIR ground truth, median error: {e_theirs.median():6.2f} deg")
    if "angular_error" in df.columns:
        print(f"  3. Recorded angular_error column, median: {df['angular_error'].median():6.2f} deg")


if __name__ == "__main__":
    main()
