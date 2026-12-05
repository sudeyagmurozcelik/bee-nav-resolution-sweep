"""
Train and test with the authors' own train.py and test.py on the CyberZoo data,
to check that our pipeline gives errors in the same range.

The repository is not edited. Three things are patched at runtime: the config is
passed in directly, the Unix 'cp' call in RectilinearProcessor.run() is replaced
with shutil (Windows), and update_predictions() creates float columns (pandas 3).
Training is skipped if the network file already exists.

update_predictions_float() is adapted from test.py in the Bee-Nav repository,
Copyright (c) 2026 MAVLab, Delft University of Technology, MIT License.

    python reproduce_authors.py
"""

import os
import shutil

import numpy as np
import pandas as pd

import test as authors_test
import train as authors_train
from utils.reclinear_processor import RectilinearProcessor

TRAIN_DIR = "data/train/cyberzoo_rich_learning"
TEST_DIR = "data/test/cyberzoo_rich_homing_synced"
SUFFIX = "_rgb_small_full_nowindcorrected_Batch4Coloraug"     # the name train.py builds from this config
NETWORK_NAME = f"gazenet_{os.path.basename(TRAIN_DIR)}{SUFFIX}"

CONFIG = {
    "input_size": "192x1800",
    "rgb": True,
    "crop_type": "full",
    "net_size": "small",                 # 868-parameter compact network, as used indoors in the paper
    "wind_correction": False,            # indoor data
    "additional_suffix": "_Batch4Coloraug",
    "training_data_path": TRAIN_DIR,
    "num_epochs": 1,
    "testing_data_path": TEST_DIR,
    "network_path": f"./networks/{NETWORK_NAME}.pth",
}


def portable_run(self, _original=RectilinearProcessor.run):
    """Original run(), with the Unix 'cp' call replaced by shutil.copy."""
    os.makedirs(self.output_location, exist_ok=True)
    shutil.copy(self.csv_location, self.output_location)
    real_system = os.system
    os.system = lambda cmd: 0            # skip the 'cp' call inside the original method
    try:
        _original(self)
    finally:
        os.system = real_system


def update_predictions_float(preprocessed_data_path, net, model, transform):
    """Copy of test.update_predictions with float-initialised columns (pandas 3 compatible)."""
    csv_path = os.path.join(preprocessed_data_path, "data.csv")
    image_info = pd.read_csv(csv_path)
    image_info[f"{model}_output"] = 0.0
    image_info[f"{model}_distance"] = 0.0
    print("Predicting...")
    for file in os.listdir(preprocessed_data_path):
        if file.endswith(".jpg"):
            pred, conf = authors_test.predict(os.path.join(preprocessed_data_path, file), transform, net)
            i, date, time = file.split("_")[0], file.split("_")[1], file.split("_")[2].split(".")[0]
            idx = image_info[image_info["path_idx"] == f"{i}_{date}_{time}"].index[0]
            image_info.at[idx, f"{model}_output"] = pred
            image_info.at[idx, f"{model}_distance"] = conf
    image_info.to_csv(csv_path, index=False)
    print("Done")


def angle_diff_deg(a, b):
    return np.abs(np.rad2deg(np.arctan2(np.sin(a - b), np.cos(a - b))))


def main():
    RectilinearProcessor.run = portable_run
    authors_train.load_config = lambda path: CONFIG
    authors_test.load_config = lambda path: CONFIG
    authors_test.update_predictions = update_predictions_float
    os.makedirs("networks", exist_ok=True)
    os.makedirs("training_logs", exist_ok=True)

    if os.path.isfile(CONFIG["network_path"]):
        print(f"1/3 Trained network found ({CONFIG['network_path']}), skipping training.")
    else:
        print("1/3 Training with the authors' train.py (seed 38, 1 epoch)...")
        authors_train.main()

    print("2/3 Predicting on the homing flight with the authors' test.py...")
    authors_test.main()

    print("3/3 Scoring")
    test_name = os.path.basename(TEST_DIR)
    csv_path = f"./data/preprocessed_test/{test_name}{SUFFIX}/data.csv"
    df = pd.read_csv(csv_path)
    ours = angle_diff_deg(df[f"{NETWORK_NAME}_output"], df["ground_truth_angle"])
    dist = np.hypot(df["pos_x_mocap"], df["pos_y_mocap"])
    print(f"  Network retrained with the authors' code: median error {ours.median():.1f} deg "
          f"(inside 3.44 m: {ours[dist <= 3.44].median():.1f}, outside: {ours[dist > 3.44].median():.1f})")
    print(f"  Reference network recorded in data.csv:   median error {df['angular_error'].median():.1f} deg "
          f"(inside 3.44 m: {df['angular_error'][dist <= 3.44].median():.1f}, "
          f"outside: {df['angular_error'][dist > 3.44].median():.1f})")


if __name__ == "__main__":
    main()
