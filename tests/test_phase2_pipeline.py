# File: C:\AeroSentry_Final\tests\test_phase2_pipeline.py
# Automated Phase 2 Unit, Negative, and Leakage-Regression Test Suite

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(r"C:\AeroSentry_Final")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import (
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    FEATURE_NAMES,
    inmp441_highpass,
    standardize_window,
    extract_acoustic_features,
)

MANIFEST_PATH = ROOT_DIR / "artifacts" / "manifests" / "acoustic_manifest.csv"
FEATURES_NPZ_PATH = ROOT_DIR / "artifacts" / "processed" / "acoustic_features_v2.npz"


class TestFeatureExtractionUnit(unittest.TestCase):
    def test_highpass_attenuates_subsonic_preserves_rotor_band(self):
        t = np.arange(WINDOW_SAMPLES) / float(SAMPLE_RATE)
        low_20hz = np.sin(2.0 * np.pi * 20.0 * t).astype(np.float32)
        rotor_200hz = np.sin(2.0 * np.pi * 200.0 * t).astype(np.float32)

        hp_low = inmp441_highpass(low_20hz)
        hp_rotor = inmp441_highpass(rotor_200hz)

        rms_low = np.sqrt(np.mean(hp_low[1600:] ** 2))
        rms_rotor = np.sqrt(np.mean(hp_rotor[1600:] ** 2))
        self.assertLess(rms_low, 0.15, "60 Hz high-pass failed to attenuate 20 Hz signal")
        self.assertGreater(rms_rotor, 0.60, "60 Hz high-pass over-attenuated 200 Hz rotor signal")

    def test_standardize_window_pad_and_crop(self):
        short_sig = np.ones(10000, dtype=np.float32)
        long_sig = np.ones(24000, dtype=np.float32)
        self.assertEqual(standardize_window(short_sig).shape, (WINDOW_SAMPLES,))
        self.assertEqual(standardize_window(long_sig).shape, (WINDOW_SAMPLES,))

    def test_gain_invariance_closes_dataset_gain_shortcut(self):
        t = np.arange(WINDOW_SAMPLES) / float(SAMPLE_RATE)
        sig = (
            0.5 * np.sin(2.0 * np.pi * 180.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 360.0 * t)
        ).astype(np.float32)
        f_full, d_full = extract_acoustic_features(sig)
        f_quiet, d_quiet = extract_acoustic_features(sig * 0.1)

        self.assertEqual(f_full.shape, (40,))
        self.assertEqual(f_full.dtype, np.float32)
        np.testing.assert_allclose(f_full, f_quiet, rtol=1e-3, atol=1e-3)
        self.assertGreater(d_full["log_rms_db"] - d_quiet["log_rms_db"], 19.0)

    def test_rotor_harmonics_vs_white_noise_physical_consistency(self):
        rng = np.random.default_rng(42)
        t = np.arange(WINDOW_SAMPLES) / float(SAMPLE_RATE)
        rotor = (
            0.6 * np.sin(2.0 * np.pi * 180.0 * t)
            + 0.3 * np.sin(2.0 * np.pi * 360.0 * t)
        ).astype(np.float32)
        noise = rng.normal(0.0, 0.2, WINDOW_SAMPLES).astype(np.float32)

        f_rotor, _ = extract_acoustic_features(rotor)
        f_noise, _ = extract_acoustic_features(noise)

        idx_bpf = FEATURE_NAMES.index("pow_ratio_100_250hz")
        idx_flat = FEATURE_NAMES.index("spectral_flatness_mean")
        idx_harm = FEATURE_NAMES.index("rotor_harmonic_peak_log_ratio")

        self.assertGreater(f_rotor[idx_bpf], f_noise[idx_bpf] * 5.0)
        self.assertLess(f_rotor[idx_flat], f_noise[idx_flat])
        self.assertGreater(f_rotor[idx_harm], f_noise[idx_harm])

    def test_negative_invalid_inputs_raise_value_error(self):
        bad_nan = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
        bad_nan[100] = np.nan
        with self.assertRaises(ValueError):
            extract_acoustic_features(bad_nan)
        with self.assertRaises(ValueError):
            extract_acoustic_features(np.array([], dtype=np.float32))


class TestBuiltDatasetIntegrityAndLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MANIFEST_PATH.exists() or not FEATURES_NPZ_PATH.exists():
            raise unittest.SkipTest("Run src/build_dataset.py before running dataset integrity tests.")
        cls.df = pd.read_csv(MANIFEST_PATH)
        cls.npz = np.load(FEATURES_NPZ_PATH, allow_pickle=False)

    def test_manifest_and_npz_alignment(self):
        X = self.npz["X"]
        y = self.npz["y"]
        self.assertEqual(X.shape[0], len(self.df))
        self.assertEqual(X.shape[1], 40)
        self.assertTrue(np.all(np.isfinite(X)))
        np.testing.assert_array_equal(y, self.df["label"].values)

    def test_regression_def002_zero_group_leakage_across_splits(self):
        train_g = set(self.df.loc[self.df["split"] == "train", "group_id"])
        val_g = set(self.df.loc[self.df["split"] == "val", "group_id"])
        test_g = set(self.df.loc[self.df["split"] == "test", "group_id"])

        self.assertTrue(train_g.isdisjoint(val_g), "Group leakage between train and val")
        self.assertTrue(train_g.isdisjoint(test_g), "Group leakage between train and test")
        self.assertTrue(val_g.isdisjoint(test_g), "Group leakage between val and test")

    def test_regression_def011_def012_excluded_folders_absent(self):
        paths = self.df["original_file"].astype(str).str.lower()
        self.assertFalse(paths.str.contains("binary_drone_audio").any(), "Duplicate Binary folder leaked!")
        self.assertFalse(paths.str.contains("unknown").any(), "Contaminated unknown folder leaked!")

    def test_all_four_classes_and_both_drone_models_in_every_split(self):
        for sp in ["train", "val", "test"]:
            sub = self.df[self.df["split"] == sp]
            self.assertEqual(set(sub["label"].unique()), {0, 1, 2, 3}, f"Missing class in {sp}")
            drone_subs = set(sub.loc[sub["label"] == 3, "subgroup"].unique())
            self.assertEqual(drone_subs, {"bebop_1", "membo_1"}, f"Missing drone subgroup in {sp}")


if __name__ == "__main__":
    unittest.main(verbosity=2)