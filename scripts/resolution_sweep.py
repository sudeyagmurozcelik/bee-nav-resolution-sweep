"""
Retrain the Bee-Nav homing network at reduced panorama resolutions and measure
home-direction error on the homing flight.

Each panorama is area-downsampled to the given width (height scaled by the same
factor) and upsampled back to 1800 x 192, so the network itself never changes.
Must be run from Bee-Nav/robot_network_training/home-learning_laptop.

    python resolution_sweep.py --train data/train/cyberzoo_rich_learning \
        --test data/test/cyberzoo_rich_homing_synced --test-rotations 12 --out sweep_rot
"""

import argparse
import json
import math
import os
import shutil
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

# OpenCV 5 removed cv2.linearPolar, which the repository's preprocessing uses.
# OpenCV documents it as equivalent to warpPolar(src, src.size(), ..., flags + WARP_POLAR_LINEAR).
if not hasattr(cv2, "linearPolar"):
    def _linear_polar(src, center, max_radius, flags):
        return cv2.warpPolar(src, (src.shape[1], src.shape[0]), center, max_radius,
                             flags | cv2.WARP_POLAR_LINEAR)
    cv2.linearPolar = _linear_polar

# Bee-Nav repository code, used unchanged
from models.model_rgb import CompactCNN_rgb, InceptAttentionCNN_rgb
from generate_label import (center_gaze_direction, get_home_direction,
                            deg_to_unit_vector, get_relative_home_direction,
                            apply_color_augmentation)
from utils.reclinear_processor import RectilinearProcessor

FULL_W, FULL_H = 1800, 192
BATCH_SIZE = 4          # as in train.py
LEARNING_RATE = 9e-4    # as in train.py


# Preprocessing (raw annular camera image -> 192 x 1800 panorama), cached
def preprocess(raw_dir, cache_dir, wind_correction):
    """Unwrap every raw image once with the repository's RectilinearProcessor.
    Re-implements RectilinearProcessor.run() without the shell 'cp' call,
    so it also works on Windows."""
    csv_path = os.path.join(raw_dir, "data.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"No data.csv in {raw_dir}")
    done_flag = os.path.join(cache_dir, ".done")
    if os.path.isfile(done_flag):
        return cache_dir
    os.makedirs(cache_dir, exist_ok=True)
    proc = RectilinearProcessor(raw_dir, csv_path, cache_dir,
                                wind_correction=wind_correction,
                                crop_type="full", input_size="192x1800")
    shutil.copy(csv_path, os.path.join(cache_dir, "data.csv"))
    proc.mask, proc.x, proc.y, proc.r = proc._load_mask()
    files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".jpg"))
    for k, f in enumerate(files):
        file_id = f.split(".")[0]
        image = proc._read_image(os.path.join(raw_dir, f))
        if wind_correction:
            row = proc.df[proc.df["path_idx"] == file_id]
            proc.x, proc.y = proc._wind_correct(image, row["pitch"].values[0], row["roll"].values[0])
        proc._process_image(image, file_id)
        if k % 25 == 0:
            print(f"  preprocessed {k + 1}/{len(files)}", flush=True)
    open(done_flag, "w").close()
    return cache_dir


def load_panoramas(cache_dir):
    """Returns {path_idx: uint8 RGB array (192, 1800, 3)} and the csv."""
    df = pd.read_csv(os.path.join(cache_dir, "data.csv"))
    imgs = {}
    for f in sorted(os.listdir(cache_dir)):
        if f.endswith("_preprocessed.jpg"):
            path_idx = f[: -len("_preprocessed.jpg")]
            imgs[path_idx] = np.array(Image.open(os.path.join(cache_dir, f)).convert("RGB"))
    return imgs, df


# Resolution degradation. --downsample-axis: both (isotropic), width only or height only;
# the reduction factor is FULL_W / width in every mode.
DOWNSAMPLE_AXIS = "both"


def reduced_size(width, axis=None):
    axis = axis or DOWNSAMPLE_AXIS
    if width >= FULL_W:
        return FULL_W, FULL_H
    h_reduced = max(1, round(FULL_H * width / FULL_W))
    if axis == "width":
        return width, FULL_H
    if axis == "height":
        return FULL_W, h_reduced
    return width, h_reduced


def degrade(img, width):
    """Area-downsample (see DOWNSAMPLE_AXIS), then upsample back to 1800 x 192 so the
    fixed-size network can still read it."""
    if width >= FULL_W:
        return img
    w_small, height = reduced_size(width)
    small = cv2.resize(img, (w_small, height), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (FULL_W, FULL_H), interpolation=cv2.INTER_LINEAR)


def to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0


# Training samples: same labels and augmentation as generate_label.py, generated on the fly
def build_train_items(imgs, df):
    items = []
    for _, row in df.iterrows():
        pid = row["path_idx"]
        if pid not in imgs:
            continue
        gaze_org = int((row["heading"] * 180 / np.pi) % 360)
        home_vector = deg_to_unit_vector(get_home_direction(row["pos_x"], row["pos_y"]))
        distance = float(np.sqrt(row["pos_x"] ** 2 + row["pos_y"] ** 2))
        items.append((imgs[pid], gaze_org, home_vector, distance))
    if not items:
        raise RuntimeError("No training images matched data.csv path_idx values.")
    return items


def sample_batch(items, width, rng, color_aug, blur_range=None):
    """blur_range=(w_min, w_max): instead of the fixed training width, every sample is
    degraded to a random width drawn log-uniformly from that range (blur augmentation)."""
    xs, ys = [], []
    for _ in range(BATCH_SIZE):
        img, gaze_org, home_vector, distance = items[rng.integers(len(items))]
        gaze = int(rng.integers(1, 361))                       # same 1..360 range as generate_label.py
        img_g = center_gaze_direction(img, gaze, gaze_org)
        if color_aug and rng.random() < 0.5:                   # repo writes one plain + one colour-augmented copy
            img_g = apply_color_augmentation(img_g)
        label = get_relative_home_direction(home_vector, gaze) * distance
        w_train = width
        if blur_range:
            w_train = int(round(np.exp(rng.uniform(np.log(blur_range[0]), np.log(blur_range[1])))))
        xs.append(to_tensor(degrade(img_g, w_train)))
        ys.append(torch.tensor(label, dtype=torch.float32))
    return torch.stack(xs), torch.stack(ys)


def make_net(name):
    return CompactCNN_rgb() if name == "small" else InceptAttentionCNN_rgb()


def train_one(items, width, seed, steps, net_name, color_aug, device, blur_range=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net(net_name).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    net.train()
    t0 = time.time()
    running = 0.0
    for step in range(1, steps + 1):
        x, y = sample_batch(items, width, rng, color_aug, blur_range)
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = F.mse_loss(net(x), y)
        loss.backward()
        opt.step()
        running += loss.item()
        if step % 1000 == 0:
            print(f"    step {step}/{steps}  loss {running / 1000:.3f}", flush=True)
            running = 0.0
    return net, time.time() - t0


# Evaluation on the homing flight
def ground_truth(df, gt):
    """True home direction (radians, body frame) and true distance, as in evaluate.py."""
    out = {}
    for _, row in df.iterrows():
        if gt == "manual":
            out[row["path_idx"]] = (float(row["ground_truth"]), np.nan)
            continue
        sx = "_mocap" if gt == "mocap" else ""
        x, y, h = row[f"pos_x{sx}"], row[f"pos_y{sx}"], row[f"heading{sx}"]
        rel = get_relative_home_direction(deg_to_unit_vector(get_home_direction(x, y)),
                                          np.rad2deg(h) % 360)
        out[row["path_idx"]] = (float(np.arctan2(rel[1], rel[0])), float(np.hypot(x, y)))
    return out


@torch.no_grad()
def evaluate(net, test_imgs, gt_map, width, device, n_rot=1):
    """With n_rot > 1 each test view is also scored at n_rot evenly spaced yaw rotations.
    The view is rotated at full resolution before downsampling and the label by the same angle;
    this removes the "home is straight ahead" bias of homing-flight images."""
    net.eval()
    rows = []
    offsets = [int(round(k * 360 / n_rot)) % 360 for k in range(n_rot)]
    for pid, img in test_imgs.items():
        if pid not in gt_map:
            continue
        gt0, gt_dist = gt_map[pid]
        for d in offsets:
            view = img if d == 0 else center_gaze_direction(img, d, 0)
            o = net(to_tensor(degrade(view, width)).unsqueeze(0).to(device))[0].cpu().numpy()
            pred = float(np.arctan2(o[1], o[0]))
            gt_angle = float(np.arctan2(np.sin(gt0 - np.deg2rad(d)), np.cos(gt0 - np.deg2rad(d))))
            err = abs(np.rad2deg(np.arctan2(np.sin(pred - gt_angle), np.cos(pred - gt_angle))))
            rows.append(dict(path_idx=pid, rotation_deg=d, pred_angle=pred, gt_angle=gt_angle,
                             angular_error_deg=err, pred_distance=float(np.hypot(o[0], o[1])),
                             gt_distance=gt_dist))
    return pd.DataFrame(rows)


def constant_baseline(gt_angles):
    """Median error of the best single constant direction (a predictor that ignores the image)."""
    g = np.asarray(gt_angles)
    c = np.deg2rad(np.arange(360))
    e = np.rad2deg(np.abs(np.arctan2(np.sin(g[None] - c[:, None]), np.cos(g[None] - c[:, None]))))
    return float(np.median(e, axis=1).min())


def summarise(pred, lha_radius):
    s = dict(n_test=pred["path_idx"].nunique(),
             median_err=float(pred["angular_error_deg"].median()),
             baseline_err=constant_baseline(pred["gt_angle"]),
             mean_err=float(pred["angular_error_deg"].mean()),
             frac_below_90=float((pred["angular_error_deg"] < 90).mean()))
    if pred["gt_distance"].notna().all():
        inside = pred[pred["gt_distance"] <= lha_radius]
        outside = pred[pred["gt_distance"] > lha_radius]
        s["n_inside"], s["n_outside"] = inside["path_idx"].nunique(), outside["path_idx"].nunique()
        s["median_err_inside"] = float(inside["angular_error_deg"].median()) if len(inside) else np.nan
        s["median_err_outside"] = float(outside["angular_error_deg"].median()) if len(outside) else np.nan
        s["baseline_err_inside"] = constant_baseline(inside["gt_angle"]) if len(inside) else np.nan
        s["baseline_err_outside"] = constant_baseline(outside["gt_angle"]) if len(outside) else np.nan
        s["distance_mae"] = float((pred["pred_distance"] - pred["gt_distance"]).abs().mean())
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="raw learning-flight folder (jpgs + data.csv)")
    ap.add_argument("--test", required=True, help="raw homing-flight folder (jpgs + data.csv)")
    ap.add_argument("--wind-correction", action="store_true", help="use for OUTDOOR data only")
    ap.add_argument("--gt", default="mocap", choices=["mocap", "odometry", "manual"],
                    help="mocap for CyberZoo, manual for outdoor")
    ap.add_argument("--net", default="small", choices=["small", "inceptattention"],
                    help="small = 868-parameter compact network")
    ap.add_argument("--widths", type=int, nargs="+", default=[1800, 900, 450, 225, 112, 56, 28, 14])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=None,
                    help="training steps per run (default = one epoch of the repo's 720x augmented set)")
    ap.add_argument("--no-color-aug", action="store_true")
    ap.add_argument("--test-rotations", type=int, default=1,
                    help="evaluate each test view at this many evenly spaced virtual yaw rotations "
                         "(e.g. 12); removes the 'home is straight ahead' bias of homing-flight data")
    ap.add_argument("--train-blur", type=int, nargs=2, metavar=("W_MIN", "W_MAX"), default=None,
                    help="control experiment: train with random blur (each sample degraded to a random "
                         "width in [W_MIN, W_MAX]); test images use --widths as usual")
    ap.add_argument("--downsample-axis", default="both", choices=["both", "width", "height"],
                    help="both = isotropic (default); width = only horizontal detail removed; "
                         "height = only vertical detail removed (same reduction factor FULL_W/width)")
    ap.add_argument("--quick", action="store_true", help="3 widths, 1 seed, 1/4 steps - pipeline check")
    ap.add_argument("--out", default="sweep_results")
    args = ap.parse_args()
    global DOWNSAMPLE_AXIS
    DOWNSAMPLE_AXIS = args.downsample_axis

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    print("1/4 Preprocessing (cached after first run)…")
    tr_cache = preprocess(args.train, os.path.join(args.out, "cache", "train",
                          os.path.basename(os.path.normpath(args.train))), args.wind_correction)
    te_cache = preprocess(args.test, os.path.join(args.out, "cache", "test",
                          os.path.basename(os.path.normpath(args.test))), args.wind_correction)
    tr_imgs, tr_df = load_panoramas(tr_cache)
    te_imgs, te_df = load_panoramas(te_cache)
    items = build_train_items(tr_imgs, tr_df)
    gt_map = ground_truth(te_df, args.gt)

    # Learned homing area radius = how far the learning flight went (odometry), as in the paper.
    lha_radius = float(np.sqrt(tr_df["pos_x"] ** 2 + tr_df["pos_y"] ** 2).max())

    steps = args.steps or len(items) * 720 // BATCH_SIZE
    widths, seeds = args.widths, args.seeds
    if args.quick:
        widths, seeds, steps = [1800, 225, 28], [0], max(500, steps // 4)

    n_params = sum(p.numel() for p in make_net(args.net).parameters())
    meta = dict(train=args.train, test=args.test, net=args.net, n_params=n_params, n_train=len(items),
                train_blur=args.train_blur, downsample_axis=args.downsample_axis, test_rotations=args.test_rotations,
                n_test=len(gt_map), lha_radius_m=lha_radius, steps=steps, gt=args.gt,
                wind_correction=args.wind_correction, color_aug=not args.no_color_aug, device=device)
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"2/4 {len(items)} training images, {len(gt_map)} test images, LHA radius {lha_radius:.2f} m, "
          f"network '{args.net}' ({n_params} parameters), {steps} steps/run on {device}, "
          f"downsampling axis: {args.downsample_axis}")

    # sample strip for the figure: one homing image at every resolution
    sample_pid = sorted(te_imgs)[len(te_imgs) // 2]
    for w in widths:
        cv2.imwrite(os.path.join(args.out, f"sample_w{w}.png"),
                    cv2.cvtColor(degrade(te_imgs[sample_pid], w), cv2.COLOR_RGB2BGR))

    results_path = os.path.join(args.out, "results.csv")
    done = set()
    if os.path.isfile(results_path):            # resume an interrupted sweep
        old = pd.read_csv(results_path)
        done = set(zip(old["width"], old["seed"]))

    print("3/4 Sweep")
    total = len(widths) * len(seeds)
    k = 0
    for w in widths:
        for seed in seeds:
            k += 1
            if (w, seed) in done:
                print(f"  [{k}/{total}] width {w}, seed {seed}: already done, skipping")
                continue
            print(f"  [{k}/{total}] width {w} px ({360 / w:.2f} deg/px), seed {seed}")
            net, secs = train_one(items, w, seed, steps, args.net, not args.no_color_aug, device,
                                  args.train_blur)
            pred = evaluate(net, te_imgs, gt_map, w, device, args.test_rotations)
            pred.to_csv(os.path.join(args.out, f"pred_w{w}_s{seed}.csv"), index=False)
            w_eff, h_eff = reduced_size(w)
            row = dict(width=w, height=h_eff, effective_width=w_eff, downsample_axis=args.downsample_axis,
                       deg_per_px=360 / w_eff,
                       train_blur="" if not args.train_blur else f"{args.train_blur[0]}-{args.train_blur[1]}",
                       seed=seed, train_seconds=round(secs, 1), **summarise(pred, lha_radius))
            pd.DataFrame([row]).to_csv(results_path, mode="a", index=False,
                                       header=not os.path.isfile(results_path))
            print(f"      median angular error {row['median_err']:.1f} deg  ({secs:.0f}s)")

    print(f"4/4 Done. Results in {results_path}.  Next:  python make_figure.py --results {args.out}")


if __name__ == "__main__":
    main()
