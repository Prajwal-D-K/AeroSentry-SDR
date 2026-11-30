# File: C:\AeroSentry_Final\src\train_and_evaluate.py
# Phase 3 Reproducible Training, Baseline Comparison, Calibration, LODMO & Real SNR Stress Suite
# Fits scalers strictly on train split; preserves all legacy files untouched.

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
import time
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
import tensorflow as tf

ROOT_DIR = Path(r"C:\AeroSentry_Final")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import (
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    CLASS_NAMES,
    FEATURE_NAMES,
    extract_acoustic_features,
    standardize_window,
)

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATASETS_DIR = ROOT_DIR / "datasets"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MANIFEST_PATH = ARTIFACTS_DIR / "manifests" / "acoustic_manifest.csv"
FEATURES_NPZ_PATH = ARTIFACTS_DIR / "processed" / "acoustic_features_v2.npz"
MODEL_DIR = ARTIFACTS_DIR / "models" / "acoustic_v2"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
FIGURES_DIR = ARTIFACTS_DIR / "figures"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_train_scaler(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.mean(X_train, axis=0).astype(np.float32)
    std = (np.std(X_train, axis=0) + 1e-6).astype(np.float32)
    return mean, std


def apply_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / float(n)) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    y_one_hot = np.eye(4, dtype=np.float32)[y_true]
    brier = float(np.mean(np.sum((probs - y_one_hot) ** 2, axis=1)))
    drone_auc = float(roc_auc_score((y_true == 3).astype(np.int32), probs[:, 3]))
    report = classification_report(
        y_true, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, preds, average="weighted")), 4),
        "drone_roc_auc": round(drone_auc, 4),
        "ece_10bin": round(compute_ece(y_true, probs, n_bins=10), 4),
        "multiclass_brier": round(brier, 4),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": round(float(report[CLASS_NAMES[i]]["precision"]), 4),
                "recall": round(float(report[CLASS_NAMES[i]]["recall"]), 4),
                "f1": round(float(report[CLASS_NAMES[i]]["f1-score"]), 4),
                "support": int(report[CLASS_NAMES[i]]["support"]),
            }
            for i in range(4)
        },
    }


def build_edge_mlp(input_dim: int = 40, num_classes: int = 4) -> tf.keras.Model:
    """
    Compact BatchNorm MLP tailored for 40 heterogeneous acoustic features.
    Avoids invalid 1D spatial convolution across unrelated feature indices (DEF-007).
    """
    inp = tf.keras.Input(shape=(input_dim,), name="acoustic_40_input")
    x = tf.keras.layers.Dense(64, use_bias=False, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(inp)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    x = tf.keras.layers.Dense(32, use_bias=False, kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Dropout(0.20)(x)

    out = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probs")(x)
    model = tf.keras.Model(inputs=inp, outputs=out, name="AeroSentry_AcousticMLP_v2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_edge_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, epochs: int = 60
) -> Tuple[tf.keras.Model, Dict[str, Any]]:
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    classes = np.unique(y_tr)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_tr)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}

    model = build_edge_mlp(input_dim=X_tr.shape[1], num_classes=4)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5
        ),
    ]

    t0 = time.perf_counter()
    hist = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_va, y_va),
        epochs=epochs,
        batch_size=32,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=0,
    )
    train_sec = round(time.perf_counter() - t0, 2)
    return model, {
        "epochs_run": len(hist.history["loss"]),
        "best_val_loss": round(float(min(hist.history["val_loss"])), 4),
        "train_duration_sec": train_sec,
        "trainable_params": int(np.sum([np.prod(v.shape) for v in model.trainable_weights])),
        "history": {k: [round(float(x), 5) for x in v] for k, v in hist.history.items()},
    }


def export_tflite_models(
    model: tf.keras.Model, X_tr_scaled: np.ndarray, out_dir: Path
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    keras_path = out_dir / "aerosentry_acoustic_mlp_v2.keras"
    fp32_tflite_path = out_dir / "aerosentry_acoustic_fp32_v2.tflite"
    int8_tflite_path = out_dir / "aerosentry_acoustic_int8_v2.tflite"

    model.save(keras_path)

    # Float32 TFLite
    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(model)
    fp32_bytes = conv_fp32.convert()
    fp32_tflite_path.write_bytes(fp32_bytes)

    # Full INT8 TFLite (representative dataset drawn strictly from X_train)
    rng = np.random.default_rng(SEED)
    rep_indices = rng.choice(len(X_tr_scaled), size=min(400, len(X_tr_scaled)), replace=False)

    def representative_dataset():
        for idx in rep_indices:
            yield [X_tr_scaled[idx : idx + 1].astype(np.float32)]

    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8
    int8_bytes = conv_int8.convert()
    int8_tflite_path.write_bytes(int8_bytes)

    interp = tf.lite.Interpreter(model_path=str(int8_tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    return {
        "keras_path": str(keras_path),
        "fp32_tflite_path": str(fp32_tflite_path),
        "int8_tflite_path": str(int8_tflite_path),
        "fp32_size_kb": round(len(fp32_bytes) / 1024.0, 2),
        "int8_size_kb": round(len(int8_bytes) / 1024.0, 2),
        "int8_in_scale": float(in_det["quantization"][0]),
        "int8_in_zp": int(in_det["quantization"][1]),
        "int8_out_scale": float(out_det["quantization"][0]),
        "int8_out_zp": int(out_det["quantization"][1]),
    }


def predict_tflite_int8(tflite_path: Path, X_scaled: np.ndarray) -> Tuple[np.ndarray, float]:
    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    probs = np.zeros((len(X_scaled), 4), dtype=np.float32)
    t0 = time.perf_counter()
    for i in range(len(X_scaled)):
        q_in = np.clip(np.round(X_scaled[i : i + 1] / in_scale + in_zp), -128, 127).astype(np.int8)
        interp.set_tensor(in_det["index"], q_in)
        interp.invoke()
        q_out = interp.get_tensor(out_det["index"])[0]
        p = (q_out.astype(np.float32) - out_zp) * out_scale
        p = np.clip(p, 0.0, 1.0)
        s = float(np.sum(p))
        probs[i] = p / s if s > 1e-6 else np.full(4, 0.25, dtype=np.float32)
    avg_ms = ((time.perf_counter() - t0) / max(1, len(X_scaled))) * 1000.0
    return probs, round(avg_ms, 4)


def run_lodmo_generalization(
    X: np.ndarray, y: np.ndarray, split: np.ndarray, subgroup: np.ndarray
) -> Dict[str, Any]:
    """
    Leave-One-Drone-Model-Out (LODMO) generalization test:
      Fold A: Train on ESC-50 train + bebop_1 -> Test unseen membo_1 recall & ESC-50 test FPR.
      Fold B: Train on ESC-50 train + membo_1 -> Test unseen bebop_1 recall & ESC-50 test FPR.
    """
    results = {}
    for unseen_drone, seen_drone in [("membo_1", "bebop_1"), ("bebop_1", "membo_1")]:
        tr_mask = (split == "train") & (subgroup != unseen_drone)
        va_mask = (split == "val") & (subgroup != unseen_drone)
        unseen_mask = subgroup == unseen_drone
        nondrone_te_mask = (split == "test") & (y != 3)

        mean_f, std_f = fit_train_scaler(X[tr_mask])
        X_tr_s = apply_scaler(X[tr_mask], mean_f, std_f)
        X_va_s = apply_scaler(X[va_mask], mean_f, std_f)
        X_unseen_s = apply_scaler(X[unseen_mask], mean_f, std_f)
        X_nd_s = apply_scaler(X[nondrone_te_mask], mean_f, std_f)

        fold_res = {
            "seen_drone": seen_drone,
            "unseen_drone": unseen_drone,
            "unseen_drone_clips": int(np.sum(unseen_mask)),
            "nondrone_test_clips": int(np.sum(nondrone_te_mask)),
            "models": {},
        }

        for mname, clf in [
            ("LogisticRegression", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
            ("RBF_SVM", SVC(kernel="rbf", C=2.0, class_weight="balanced", probability=True, random_state=SEED)),
        ]:
            clf.fit(X_tr_s, y[tr_mask])
            p_unseen = clf.predict(X_unseen_s)
            p_nd = clf.predict(X_nd_s)
            fold_res["models"][mname] = {
                "unseen_drone_recall": round(float(np.mean(p_unseen == 3)), 4),
                "nondrone_false_positive_rate": round(float(np.mean(p_nd == 3)), 4),
            }

        mlp_f, _ = train_edge_mlp(X_tr_s, y[tr_mask], X_va_s, y[va_mask], epochs=50)
        p_unseen_mlp = np.argmax(mlp_f.predict(X_unseen_s, verbose=0), axis=1)
        p_nd_mlp = np.argmax(mlp_f.predict(X_nd_s, verbose=0), axis=1)
        fold_res["models"]["Edge_MLP_FP32"] = {
            "unseen_drone_recall": round(float(np.mean(p_unseen_mlp == 3)), 4),
            "nondrone_false_positive_rate": round(float(np.mean(p_nd_mlp == 3)), 4),
        }
        results[f"train_{seen_drone}_test_{unseen_drone}"] = fold_res
    return results


def run_calibrated_snr_stress_test(
    df_manifest: pd.DataFrame,
    mean_v: np.ndarray,
    std_v: np.ndarray,
    svm_model: SVC,
    mlp_model: tf.keras.Model,
    max_per_class: int = 40,
) -> Dict[str, Any]:
    """
    Genuine waveform-domain additive white Gaussian noise stress test on held-out TEST clips.
    Replaces hardcoded curves in legacy 6_advanced_benchmark_suite.py (DEF-004).
    """
    test_df = df_manifest[df_manifest["split"] == "test"].copy()
    rng = np.random.default_rng(SEED)

    selected_rows = []
    for cid in range(4):
        sub = test_df[test_df["label"] == cid]
        take = min(max_per_class, len(sub))
        idx = rng.choice(len(sub), size=take, replace=False)
        selected_rows.append(sub.iloc[idx])
    eval_df = pd.concat(selected_rows, ignore_index=True)

    # Load clean 1.0 s 16 kHz waveforms once
    clean_waves = []
    clean_labels = []
    wav_cache = {}
    for _, row in eval_df.iterrows():
        fpath = DATASETS_DIR / row["original_file"]
        key = str(fpath)
        if key not in wav_cache:
            y_wav, sr = sf.read(str(fpath), dtype="float32")
            if y_wav.ndim > 1:
                y_wav = np.mean(y_wav, axis=1).astype(np.float32)
            if sr != SAMPLE_RATE:
                y_wav = librosa.resample(y_wav, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
            wav_cache[key] = y_wav
        y_full = wav_cache[key]
        w_idx = int(row["window_idx"])
        if row["dataset"] == "ESC-50":
            seg = y_full[w_idx * WINDOW_SAMPLES : (w_idx + 1) * WINDOW_SAMPLES]
        else:
            seg = y_full
        clean_waves.append(standardize_window(seg, WINDOW_SAMPLES))
        clean_labels.append(int(row["label"]))

    clean_labels_np = np.array(clean_labels, dtype=np.int32)
    snr_levels = [-10, -5, 0, 5, 10, 15, 20, 999]  # 999 = clean (no added noise)
    snr_summary = {
        "num_heldout_test_clips": int(len(clean_waves)),
        "snr_db_levels": snr_levels,
        "rbf_svm_macro_f1": [],
        "edge_mlp_macro_f1": [],
        "edge_mlp_accuracy": [],
        "edge_mlp_drone_recall": [],
    }

    for snr_db in snr_levels:
        feats = []
        for wav in clean_waves:
            if snr_db >= 999:
                noisy = wav
            else:
                sig_pow = float(np.mean(wav ** 2) + 1e-12)
                noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
                noise = rng.normal(0.0, np.sqrt(noise_pow), size=wav.shape).astype(np.float32)
                noisy = wav + noise
            vec, _ = extract_acoustic_features(noisy, sr=SAMPLE_RATE)
            feats.append(vec)
        X_noisy_s = apply_scaler(np.vstack(feats), mean_v, std_v)

        svm_preds = svm_model.predict(X_noisy_s)
        mlp_preds = np.argmax(mlp_model.predict(X_noisy_s, verbose=0), axis=1)

        snr_summary["rbf_svm_macro_f1"].append(
            round(float(f1_score(clean_labels_np, svm_preds, average="macro")), 4)
        )
        snr_summary["edge_mlp_macro_f1"].append(
            round(float(f1_score(clean_labels_np, mlp_preds, average="macro")), 4)
        )
        snr_summary["edge_mlp_accuracy"].append(
            round(float(accuracy_score(clean_labels_np, mlp_preds)), 4)
        )
        drone_mask = clean_labels_np == 3
        snr_summary["edge_mlp_drone_recall"].append(
            round(float(np.mean(mlp_preds[drone_mask] == 3)), 4)
        )

    return snr_summary


def generate_figures(
    baseline_results: Dict[str, Any],
    int8_test_eval: Dict[str, Any],
    snr_results: Dict[str, Any],
    mlp_history: Dict[str, Any],
):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    short_labels = ["Ambient", "Avian", "Machinery", "Drone"]

    # 1. INT8 Test Confusion Matrix
    cm = np.array(int8_test_eval["confusion_matrix"])
    plt.figure(figsize=(6.8, 5.6), dpi=200)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=short_labels, yticklabels=short_labels)
    plt.title(
        f"Leakage-Free Test Confusion Matrix — Edge MLP INT8\n"
        f"Acc: {int8_test_eval['accuracy']*100:.2f}% | Macro-F1: {int8_test_eval['macro_f1']:.4f}",
        fontweight="bold",
    )
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase3_confusion_matrix_int8.png")
    plt.close()

    # 2. Baseline Comparison (Val vs Test Macro-F1)
    names = list(baseline_results.keys())
    val_f1s = [baseline_results[k]["val"]["macro_f1"] for k in names]
    test_f1s = [baseline_results[k]["test"]["macro_f1"] for k in names]
    x = np.arange(len(names))
    w = 0.36
    plt.figure(figsize=(9.0, 4.5), dpi=200)
    plt.bar(x - w / 2, val_f1s, w, label="Validation Macro-F1", color="#4C78A8")
    plt.bar(x + w / 2, test_f1s, w, label="Held-Out Test Macro-F1", color="#F58518")
    for idx in range(len(names)):
        plt.text(x[idx] - w / 2, val_f1s[idx] + 0.015, f"{val_f1s[idx]:.3f}", ha="center", fontsize=8)
        plt.text(x[idx] + w / 2, test_f1s[idx] + 0.015, f"{test_f1s[idx]:.3f}", ha="center", fontsize=8)
    plt.xticks(x, names, rotation=15, ha="right")
    plt.ylim(0, 1.08)
    plt.ylabel("Macro-F1 Score")
    plt.title("Phase 3 Model & Baseline Comparison (Group-Disjoint Splits)", fontweight="bold")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase3_baseline_comparison.png")
    plt.close()

    # 3. Genuine Waveform SNR Stress Test
    snrs = snr_results["snr_db_levels"][:-1]
    plt.figure(figsize=(7.8, 4.6), dpi=200)
    plt.plot(snrs, [v * 100 for v in snr_results["edge_mlp_macro_f1"][:-1]], "b-o", lw=2.2, label="Edge MLP Macro-F1 (%)")
    plt.plot(snrs, [v * 100 for v in snr_results["rbf_svm_macro_f1"][:-1]], "g--s", lw=2.0, label="RBF-SVM Macro-F1 (%)")
    plt.plot(snrs, [v * 100 for v in snr_results["edge_mlp_drone_recall"][:-1]], "r:^", lw=2.0, label="Edge MLP Drone Recall (%)")
    plt.axhline(snr_results["edge_mlp_macro_f1"][-1] * 100, color="navy", ls="-.", alpha=0.5, label="Clean Test Baseline (MLP)")
    plt.xlabel("Injected Additive White Gaussian Noise SNR (dB)")
    plt.ylabel("Score (%)")
    plt.title(f"Genuine Acoustic SNR Stress Test (N={snr_results['num_heldout_test_clips']} Held-Out Clips)", fontweight="bold")
    plt.ylim(0, 105)
    plt.legend(loc="lower right", fontsize=8.5)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase3_real_snr_stress_test.png")
    plt.close()

    # 4. MLP Training Curves
    plt.figure(figsize=(9.0, 3.8), dpi=200)
    plt.subplot(1, 2, 1)
    plt.plot(mlp_history["loss"], label="Train Loss")
    plt.plot(mlp_history["val_loss"], label="Val Loss", ls="--")
    plt.title("Edge MLP Loss")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(mlp_history["accuracy"], label="Train Acc")
    plt.plot(mlp_history["val_accuracy"], label="Val Acc", ls="--")
    plt.title("Edge MLP Accuracy")
    plt.xlabel("Epoch")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase3_mlp_training_curves.png")
    plt.close()


def main():
    print("=" * 72)
    print("AEROSENTRY PHASE 3 — BASELINES, EDGE MLP, INT8 EXPORT & STRESS TESTS")
    print("=" * 72)

    if not FEATURES_NPZ_PATH.exists() or not MANIFEST_PATH.exists():
        raise FileNotFoundError("Phase 2 artifacts missing. Run src/build_dataset.py first.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    npz = np.load(FEATURES_NPZ_PATH, allow_pickle=False)
    df_manifest = pd.read_csv(MANIFEST_PATH)
    X = npz["X"]
    y = npz["y"]
    split = npz["split"]
    subgroup = npz["subgroup"]

    tr_mask = split == "train"
    va_mask = split == "val"
    te_mask = split == "test"

    # Fit scaler STRICTLY on training set (closes DEF-002)
    mean_v, std_v = fit_train_scaler(X[tr_mask])
    X_tr = apply_scaler(X[tr_mask], mean_v, std_v)
    X_va = apply_scaler(X[va_mask], mean_v, std_v)
    X_te = apply_scaler(X[te_mask], mean_v, std_v)
    y_tr, y_va, y_te = y[tr_mask], y[va_mask], y[te_mask]

    np.savez(MODEL_DIR / "scaler_train_only_v2.npz", mean=mean_v, std=std_v)

    # 1. Classical Baselines (identical splits & scaling)
    print("[1/5] Training & evaluating classical baselines...")
    baselines = {
        "EXP_BASE_MAJORITY": DummyClassifier(strategy="most_frequent"),
        "EXP_BASE_LOGREG": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        "EXP_BASE_RF": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "EXP_BASE_RBF_SVM": SVC(kernel="rbf", C=2.0, class_weight="balanced", probability=True, random_state=SEED),
    }

    eval_table = {}
    fitted_baselines = {}
    for exp_id, clf in baselines.items():
        clf.fit(X_tr, y_tr)
        fitted_baselines[exp_id] = clf
        va_probs = clf.predict_proba(X_va)
        te_probs = clf.predict_proba(X_te)
        eval_table[exp_id] = {
            "val": evaluate_predictions(y_va, va_probs),
            "test": evaluate_predictions(y_te, te_probs),
        }
        print(
            f"      -> {exp_id:18s} | Val Macro-F1: {eval_table[exp_id]['val']['macro_f1']:.4f} "
            f"| Test Macro-F1: {eval_table[exp_id]['test']['macro_f1']:.4f} "
            f"| Test Acc: {eval_table[exp_id]['test']['accuracy']*100:.2f}%"
        )

    # 2. Compact Edge MLP (Float32)
    print("[2/5] Training compact Edge MLP (40 -> 64 -> 32 -> 4)...")
    mlp_model, mlp_train_info = train_edge_mlp(X_tr, y_tr, X_va, y_va, epochs=60)
    mlp_va_probs = mlp_model.predict(X_va, verbose=0)
    mlp_te_probs = mlp_model.predict(X_te, verbose=0)
    eval_table["EXP_EDGE_MLP_FP32"] = {
        "val": evaluate_predictions(y_va, mlp_va_probs),
        "test": evaluate_predictions(y_te, mlp_te_probs),
    }
    print(
        f"      -> EXP_EDGE_MLP_FP32  | Val Macro-F1: {eval_table['EXP_EDGE_MLP_FP32']['val']['macro_f1']:.4f} "
        f"| Test Macro-F1: {eval_table['EXP_EDGE_MLP_FP32']['test']['macro_f1']:.4f} "
        f"| Test Acc: {eval_table['EXP_EDGE_MLP_FP32']['test']['accuracy']*100:.2f}% "
        f"| Params: {mlp_train_info['trainable_params']}"
    )

    # 3. Export Float32 & INT8 TFLite and verify quantization equivalence
    print("[3/5] Exporting & verifying INT8 TFLite model...")
    export_info = export_tflite_models(mlp_model, X_tr, MODEL_DIR)
    int8_va_probs, _ = predict_tflite_int8(Path(export_info["int8_tflite_path"]), X_va)
    int8_te_probs, host_int8_ms = predict_tflite_int8(Path(export_info["int8_tflite_path"]), X_te)
    eval_table["EXP_EDGE_MLP_INT8"] = {
        "val": evaluate_predictions(y_va, int8_va_probs),
        "test": evaluate_predictions(y_te, int8_te_probs),
    }
    fp32_int8_agreement = float(
        np.mean(np.argmax(mlp_te_probs, axis=1) == np.argmax(int8_te_probs, axis=1))
    )
    print(
        f"      -> EXP_EDGE_MLP_INT8  | Test Macro-F1: {eval_table['EXP_EDGE_MLP_INT8']['test']['macro_f1']:.4f} "
        f"| Size: {export_info['int8_size_kb']} KB | Host Latency: {host_int8_ms} ms/frame "
        f"| FP32-INT8 Agreement: {fp32_int8_agreement*100:.2f}%"
    )

    # 4. Leave-One-Drone-Model-Out (LODMO) Generalization Test
    print("[4/5] Running Leave-One-Drone-Model-Out (bebop_1 <-> membo_1) generalization test...")
    lodmo_results = run_lodmo_generalization(X, y, split, subgroup)
    for k, v in lodmo_results.items():
        print(f"      -> {k}: {v['models']}")

    # 5. Genuine Waveform-Domain SNR Stress Test on Held-Out Test Clips
    print("[5/5] Running genuine waveform SNR stress test (-10 dB to +20 dB) on held-out test clips...")
    snr_results = run_calibrated_snr_stress_test(
        df_manifest, mean_v, std_v, fitted_baselines["EXP_BASE_RBF_SVM"], mlp_model, max_per_class=40
    )

    # Save versioned model metadata for deployment consistency (Phase 13 / Section 14.5)
    metadata = {
        "model_version": "aerosentry_acoustic_v2",
        "seed": SEED,
        "dataset_manifest_sha256": sha256_file(MANIFEST_PATH),
        "features_npz_sha256": sha256_file(FEATURES_NPZ_PATH),
        "sample_rate_hz": SAMPLE_RATE,
        "window_samples": WINDOW_SAMPLES,
        "feature_names": FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "scaler_fit_split": "train_only",
        "scaler_mean": [float(v) for v in mean_v],
        "scaler_std": [float(v) for v in std_v],
        "export_info": export_info,
        "measured_host_int8_latency_ms": host_int8_ms,
        "fp32_int8_test_agreement": round(fp32_int8_agreement, 4),
    }
    with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    full_report = {
        "experiment_group": "PHASE3_ACOUSTIC_V2",
        "seed": SEED,
        "dataset_manifest_sha256": metadata["dataset_manifest_sha256"],
        "models": eval_table,
        "mlp_training": {k: v for k, v in mlp_train_info.items() if k != "history"},
        "export_and_quantization": {
            **export_info,
            "measured_host_int8_latency_ms": host_int8_ms,
            "fp32_int8_test_agreement": round(fp32_int8_agreement, 4),
        },
        "lodmo_generalization": lodmo_results,
        "calibrated_snr_stress_test": snr_results,
    }
    report_path = REPORTS_DIR / "phase3_evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    generate_figures(eval_table, eval_table["EXP_EDGE_MLP_INT8"]["test"], snr_results, mlp_train_info["history"])

    print("\n" + "=" * 72)
    print("[SUCCESS] Phase 3 evaluation report saved to:", report_path)
    print("[SUCCESS] Versioned model artifacts saved to:", MODEL_DIR)
    print("[SUCCESS] Verified figures saved to:", FIGURES_DIR)
    print("=" * 72)


if __name__ == "__main__":
    main()