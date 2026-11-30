# File: C:\AeroSentry_Final\tests\test_phase3_models.py
# Automated Phase 3 Model, Quantization, Scaler-Leakage Regression & Metadata Tests

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import sys
import json
import unittest
from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT_DIR = Path(r"C:\AeroSentry_Final")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

FEATURES_NPZ = ROOT_DIR / "artifacts" / "processed" / "acoustic_features_v2.npz"
MODEL_DIR = ROOT_DIR / "artifacts" / "models" / "acoustic_v2"
META_PATH = MODEL_DIR / "model_metadata.json"
SCALER_PATH = MODEL_DIR / "scaler_train_only_v2.npz"
INT8_PATH = MODEL_DIR / "aerosentry_acoustic_int8_v2.tflite"
REPORT_PATH = ROOT_DIR / "artifacts" / "reports" / "phase3_evaluation_report.json"


class TestPhase3ModelArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not META_PATH.exists() or not INT8_PATH.exists():
            raise unittest.SkipTest("Run src/train_and_evaluate.py first.")
        cls.npz = np.load(FEATURES_NPZ, allow_pickle=False)
        cls.scaler = np.load(SCALER_PATH)
        with open(META_PATH, "r", encoding="utf-8") as f:
            cls.meta = json.load(f)
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            cls.report = json.load(f)

    def test_regression_def002_scaler_fit_strictly_on_train_only(self):
        X = self.npz["X"]
        split = self.npz["split"]
        X_tr = X[split == "train"]
        expected_mean = np.mean(X_tr, axis=0).astype(np.float32)
        expected_std = (np.std(X_tr, axis=0) + 1e-6).astype(np.float32)

        np.testing.assert_allclose(self.scaler["mean"], expected_mean, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(self.scaler["std"], expected_std, rtol=1e-5, atol=1e-5)

        # Ensure it does NOT equal full-dataset mean
        full_mean = np.mean(X, axis=0).astype(np.float32)
        self.assertFalse(np.allclose(self.scaler["mean"], full_mean, rtol=1e-6, atol=1e-6))

    def test_metadata_matches_scaler_and_feature_schema(self):
        self.assertEqual(len(self.meta["feature_names"]), 40)
        self.assertEqual(len(self.meta["class_names"]), 4)
        np.testing.assert_allclose(self.meta["scaler_mean"], self.scaler["mean"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(self.meta["scaler_std"], self.scaler["std"], rtol=1e-5, atol=1e-5)

    def test_int8_tflite_inference_shapes_finiteness_and_probabilities(self):
        interp = tf.lite.Interpreter(model_path=str(INT8_PATH))
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]

        self.assertEqual(list(in_det["shape"]), [1, 40])
        self.assertEqual(list(out_det["shape"]), [1, 4])
        self.assertEqual(in_det["dtype"], np.int8)
        self.assertEqual(out_det["dtype"], np.int8)

        in_scale, in_zp = in_det["quantization"]
        out_scale, out_zp = out_det["quantization"]

        X_te = self.npz["X"][self.npz["split"] == "test"][:16]
        X_te_s = (X_te - self.scaler["mean"]) / self.scaler["std"]
        for i in range(len(X_te_s)):
            q_in = np.clip(np.round(X_te_s[i : i + 1] / in_scale + in_zp), -128, 127).astype(np.int8)
            interp.set_tensor(in_det["index"], q_in)
            interp.invoke()
            q_out = interp.get_tensor(out_det["index"])[0]
            probs = (q_out.astype(np.float32) - out_zp) * out_scale
            self.assertTrue(np.all(np.isfinite(probs)))
            self.assertAlmostEqual(float(np.sum(probs)), 1.0, delta=0.08)

    def test_edge_mlp_beats_majority_baseline_and_matches_int8(self):
        maj_f1 = self.report["models"]["EXP_BASE_MAJORITY"]["test"]["macro_f1"]
        int8_f1 = self.report["models"]["EXP_EDGE_MLP_INT8"]["test"]["macro_f1"]
        agree = self.report["export_and_quantization"]["fp32_int8_test_agreement"]

        self.assertGreater(int8_f1, maj_f1 + 0.40)
        self.assertGreaterEqual(agree, 0.95)

    def test_real_snr_curve_is_monotonic_or_degrades_at_minus10db(self):
        snr = self.report["calibrated_snr_stress_test"]
        f1_minus10 = snr["edge_mlp_macro_f1"][0]
        f1_clean = snr["edge_mlp_macro_f1"][-1]
        self.assertGreater(f1_clean, f1_minus10)


if __name__ == "__main__":
    unittest.main(verbosity=2)