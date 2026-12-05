# Bee-Nav resolution sweep

How much image resolution does the Bee-Nav homing network need?

[Bee-Nav](https://github.com/tudelft/Bee-Nav) ([Ou et al., *Nature* 653, 2026](https://www.nature.com/articles/s41586-026-10461-3)) trains an 868-parameter CNN that predicts the direction home from a single 1800 x 192 panorama. I retrained this network from scratch at eight panorama widths, from 1800 px down to 14 px, on the indoor CyberZoo dataset (43 training images, 92 test images with motion-capture ground truth), and measured the error in the predicted home direction.

![Results](results/sweep_rot/figure_resolution_frontier.png)

## Results

| Experiment | Test images | Seeds | Result |
| --- | --- | --- | --- |
| Full resolution vs 28-112 px | 82 inside learned area | 15 at 1800 and 28 px, 5 otherwise | 29.6° vs 19.6-22.2° |
| 14 px | 82 inside learned area | 5 | 30.5°, 1 of 5 seeds fails |
| Paired: 1800 vs 28 px | all 92 | 15 | 26.7° (IQR 23.7-33.4) vs 19.4° (IQR 18.8-20.9), 28 px lower in 15/15, sign test p = 0.00006 |
| Single axis at 28 px: full / width only / height only / both | 82 inside learned area | 5 | 27.8° / 24.2° / 24.5° / 20.1° |

All errors are per-image medians of the absolute angular error.

- Widths of 28-112 px give lower error than full resolution, and at 28 px training is much more consistent across seeds.
- Downsampling only one axis gives a smaller gain than downsampling both.
- This is one indoor environment with little training data. It measures direction accuracy only, not closed-loop homing.

## Evaluation

During the homing flight the drone mostly faces home, so the constant guess "home is straight ahead" already scores 8° on the original test images. To remove this bias, every test view is scored at 12 virtual yaw rotations (30° apart), which brings any image-blind predictor to 90°. Rotations are applied at full resolution before downsampling, and the label is rotated by the same angle.

Checks (in `offline_checks.py`): full label shuffle gives ~90° at every width; shuffling images while keeping the rotation gives 29-36°; error is flat across rotation angles; predictions rotate with the view.

## Files

| File | Purpose |
| --- | --- |
| `scripts/resolution_sweep.py` | Train and test at each width and seed |
| `scripts/offline_checks.py` | Per-image error and controls from saved predictions |
| `scripts/make_figure.py` | Figure above |
| `scripts/compare_axes.py` | Width-only vs height-only vs both |
| `scripts/check_reference.py` | Our ground truth vs the authors' (0.00° difference) |
| `scripts/reproduce_authors.py` | Run the authors' own train.py / test.py for comparison |
| `results/` | `results.csv`, per-run predictions (`pred_w*_s*.csv`) and summaries |

## Reproducing

The scripts import code from the Bee-Nav repository and must be run from its `home-learning_laptop` folder.

```
git clone https://github.com/tudelft/Bee-Nav.git
git clone https://github.com/sudeyagmurozcelik/bee-nav-resolution-sweep.git
pip install -r bee-nav-resolution-sweep/requirements.txt
cp bee-nav-resolution-sweep/scripts/*.py Bee-Nav/robot_network_training/home-learning_laptop/
cd Bee-Nav/robot_network_training/home-learning_laptop
```

Download the robot training data (link in `robot_network_training/README.md` of Bee-Nav) and put `cyberzoo_rich_learning` in `data/train/`, `cyberzoo_rich_homing_synced` in `data/test/`, and the CyberZoo `mask.pkl` in `utils/`.

```
# main sweep, 8 widths x 5 seeds
python resolution_sweep.py --train data/train/cyberzoo_rich_learning --test data/test/cyberzoo_rich_homing_synced --seeds 0 1 2 3 4 --test-rotations 12 --out sweep_rot

# 10 more seeds at 1800 and 28 px
python resolution_sweep.py --train data/train/cyberzoo_rich_learning --test data/test/cyberzoo_rich_homing_synced --widths 1800 28 --seeds 5 6 7 8 9 10 11 12 13 14 --test-rotations 12 --out sweep_rot

python offline_checks.py --results sweep_rot
python make_figure.py --results sweep_rot

# single-axis downsampling
python resolution_sweep.py --train data/train/cyberzoo_rich_learning --test data/test/cyberzoo_rich_homing_synced --widths 28 --seeds 0 1 2 3 4 --test-rotations 12 --downsample-axis width --out sweep_axis_width
python resolution_sweep.py --train data/train/cyberzoo_rich_learning --test data/test/cyberzoo_rich_homing_synced --widths 28 --seeds 0 1 2 3 4 --test-rotations 12 --downsample-axis height --out sweep_axis_height
python compare_axes.py
```

Each training run takes 1-2 minutes on a laptop CPU.

## License

MIT. The Bee-Nav code and data belong to MAVLab, TU Delft, and are not included here.
