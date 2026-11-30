# File: C:\AeroSentry_Final\src\build_dataset.py
# Phase 2 Leakage-Free Acoustic Dataset Builder & Provenance Manifest Generator
# Preserves all legacy files untouched; writes strictly into C:\AeroSentry_Final\artifacts\

import re
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(r"C:\AeroSentry_Final")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import (
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    MIN_ACTIVE_PEAK,
    MIN_ACTIVE_RMS,
    CLASS_NAMES,
    FEATURE_NAMES,
    extract_acoustic_features,
)

DATASETS_DIR = ROOT_DIR / "datasets"
ESC_META = DATASETS_DIR / "ESC-50" / "meta" / "esc50.csv"
ESC_AUDIO = DATASETS_DIR / "ESC-50" / "audio"
DRONE_MULTI_DIR = DATASETS_DIR / "DroneAudioDataset" / "Multiclass_Drone_Audio"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MANIFEST_PATH = ARTIFACTS_DIR / "manifests" / "acoustic_manifest.csv"
FEATURES_NPZ_PATH = ARTIFACTS_DIR / "processed" / "acoustic_features_v2.npz"
SUMMARY_PATH = ARTIFACTS_DIR / "reports" / "phase2_build_summary.json"

ESC_CLASS_MAP = {
    "wind": 0, "rain": 0, "thunderstorm": 0, "sea_waves": 0, "crackling_fire": 0,
    "chirping_birds": 1, "crow": 1, "rooster": 1, "hen": 1, "insects": 1,
    "engine": 2, "chainsaw": 2, "hand_saw": 2, "vacuum_cleaner": 2, "car_horn": 2,
}

SESSIONS_PER_DRONE_BLOCK = 5  # Packs 5 consecutive drone sessions (~25 s) into one split group


def file_md5(fpath: Path) -> str:
    h = hashlib.md5()
    with open(fpath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_session_key(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"([_\-]\d+)+_?$", "", stem)
    return cleaned if cleaned else stem


def ingest_esc50():
    """Loads selected ESC-50 clips, slices into 5x 1.0 s active windows, grouped by src_file."""
    if not ESC_META.exists():
        raise FileNotFoundError(f"Missing ESC-50 metadata: {ESC_META}")

    df = pd.read_csv(ESC_META)
    sub = df[df["category"].isin(ESC_CLASS_MAP.keys())].copy()
    sub = sub.sort_values("filename").reset_index(drop=True)

    features_list = []
    manifest_rows = []
    stats = {"files_read": 0, "windows_kept": 0, "windows_rejected_silent": 0, "errors": 0}

    for _, row in sub.iterrows():
        fpath = ESC_AUDIO / row["filename"]
        if not fpath.exists():
            stats["errors"] += 1
            continue

        try:
            y, sr = sf.read(str(fpath), dtype="float32")
            if y.ndim > 1:
                y = np.mean(y, axis=1).astype(np.float32)
            if sr != SAMPLE_RATE:
                y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
        except Exception:
            stats["errors"] += 1
            continue

        stats["files_read"] += 1
        md5_hex = file_md5(fpath)
        label = int(ESC_CLASS_MAP[row["category"]])
        group_id = f"esc50_src_{row['src_file']}"
        subgroup = f"esc50_{row['category']}"

        # Non-overlapping 1.0 s slices (up to 5 per 5.0 s clip)
        n_windows = max(1, len(y) // WINDOW_SAMPLES)
        for w_idx in range(n_windows):
            start = w_idx * WINDOW_SAMPLES
            seg = y[start : start + WINDOW_SAMPLES]
            if len(seg) < WINDOW_SAMPLES // 2:
                continue

            vec, diag = extract_acoustic_features(seg, sr=SAMPLE_RATE)
            if diag["raw_peak"] < MIN_ACTIVE_PEAK or diag["raw_rms"] < MIN_ACTIVE_RMS:
                stats["windows_rejected_silent"] += 1
                continue

            features_list.append(vec)
            manifest_rows.append(
                {
                    "dataset": "ESC-50",
                    "original_file": str(fpath.relative_to(DATASETS_DIR)),
                    "file_md5": md5_hex,
                    "window_idx": w_idx,
                    "group_id": group_id,
                    "subgroup": subgroup,
                    "label": label,
                    "orig_sr": int(sr),
                    "window_sec": round(len(seg) / float(SAMPLE_RATE), 4),
                    "raw_rms": round(diag["raw_rms"], 6),
                    "raw_peak": round(diag["raw_peak"], 6),
                }
            )
            stats["windows_kept"] += 1

    return features_list, manifest_rows, stats


def ingest_drone_multiclass():
    """
    Loads ONLY bebop_1 and membo_1 from DroneAudioDataset/Multiclass_Drone_Audio.
    Excludes Binary_Drone_Audio (duplicate) and unknown (ESC-50 contamination, DEF-012).
    """
    if not DRONE_MULTI_DIR.exists():
        raise FileNotFoundError(f"Missing DroneAudioDataset multiclass folder: {DRONE_MULTI_DIR}")

    features_list = []
    manifest_rows = []
    seen_md5 = set()
    stats = {
        "files_read": 0,
        "clips_kept": 0,
        "clips_rejected_silent": 0,
        "clips_rejected_duplicate": 0,
        "errors": 0,
    }

    for drone_model in ["bebop_1", "membo_1"]:
        folder = DRONE_MULTI_DIR / drone_model
        wavs = sorted(folder.glob("*.wav"))

        unique_sessions = sorted({extract_session_key(w.name) for w in wavs})
        session_to_block = {
            sess: f"drone_{drone_model}_blk_{idx // SESSIONS_PER_DRONE_BLOCK:02d}"
            for idx, sess in enumerate(unique_sessions)
        }

        for fpath in wavs:
            md5_hex = file_md5(fpath)
            if md5_hex in seen_md5:
                stats["clips_rejected_duplicate"] += 1
                continue
            seen_md5.add(md5_hex)

            try:
                y, sr = sf.read(str(fpath), dtype="float32")
                if y.ndim > 1:
                    y = np.mean(y, axis=1).astype(np.float32)
            except Exception:
                stats["errors"] += 1
                continue

            stats["files_read"] += 1
            vec, diag = extract_acoustic_features(y, sr=int(sr))
            if diag["raw_peak"] < MIN_ACTIVE_PEAK or diag["raw_rms"] < MIN_ACTIVE_RMS:
                stats["clips_rejected_silent"] += 1
                continue

            sess_key = extract_session_key(fpath.name)
            group_id = session_to_block[sess_key]

            features_list.append(vec)
            manifest_rows.append(
                {
                    "dataset": "DroneAudioDataset_Multiclass",
                    "original_file": str(fpath.relative_to(DATASETS_DIR)),
                    "file_md5": md5_hex,
                    "window_idx": 0,
                    "group_id": group_id,
                    "subgroup": drone_model,
                    "label": 3,
                    "orig_sr": int(sr),
                    "window_sec": round(len(y) / float(sr), 4),
                    "raw_rms": round(diag["raw_rms"], 6),
                    "raw_peak": round(diag["raw_peak"], 6),
                }
            )
            stats["clips_kept"] += 1

    return features_list, manifest_rows, stats


def assign_group_splits(df_manifest: pd.DataFrame) -> np.ndarray:
    """
    Assigns strict group-disjoint stratified splits using StratifiedGroupKFold(n_splits=5):
      Fold 0 -> test (20%), Fold 1 -> val (20%), Folds 2..4 -> train (60%).
    """
    sgkf = StratifiedGroupKFold(n_splits=5)
    y = df_manifest["label"].values
    groups = df_manifest["group_id"].values
    dummy_x = np.zeros((len(df_manifest), 1), dtype=np.float32)

    splits = np.empty(len(df_manifest), dtype="<U5")
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(dummy_x, y, groups)):
        if fold_idx == 0:
            splits[val_idx] = "test"
        elif fold_idx == 1:
            splits[val_idx] = "val"
        else:
            splits[val_idx] = "train"

    train_g = set(df_manifest.loc[splits == "train", "group_id"])
    val_g = set(df_manifest.loc[splits == "val", "group_id"])
    test_g = set(df_manifest.loc[splits == "test", "group_id"])
    assert train_g.isdisjoint(val_g), "CRITICAL: group overlap between train and val!"
    assert train_g.isdisjoint(test_g), "CRITICAL: group overlap between train and test!"
    assert val_g.isdisjoint(test_g), "CRITICAL: group overlap between val and test!"

    return splits


def main():
    print("=" * 72)
    print("AEROSENTRY PHASE 2 — BUILDING CLEAN, LEAKAGE-FREE ACOUSTIC DATASET")
    print("=" * 72)

    (ARTIFACTS_DIR / "manifests").mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "processed").mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "reports").mkdir(parents=True, exist_ok=True)

    print("[1/3] Ingesting ESC-50 (Classes 0, 1, 2)...")
    f_esc, m_esc, esc_stats = ingest_esc50()
    print(f"      -> {esc_stats}")

    print("[2/3] Ingesting DroneAudioDataset/Multiclass_Drone_Audio (Class 3: bebop_1 + membo_1)...")
    f_drn, m_drn, drn_stats = ingest_drone_multiclass()
    print(f"      -> {drn_stats}")

    X = np.vstack(f_esc + f_drn).astype(np.float32)
    df_manifest = pd.DataFrame(m_esc + m_drn)
    df_manifest.insert(0, "sample_id", np.arange(len(df_manifest), dtype=np.int32))

    print("[3/3] Computing strict StratifiedGroupKFold (60/20/20) splits...")
    splits = assign_group_splits(df_manifest)
    df_manifest["split"] = splits

    assert X.shape == (len(df_manifest), 40)
    assert np.all(np.isfinite(X)), "Feature matrix contains NaN/Inf!"

    df_manifest.to_csv(MANIFEST_PATH, index=False)
    np.savez_compressed(
        FEATURES_NPZ_PATH,
        X=X,
        y=df_manifest["label"].to_numpy(dtype=np.int32),
        split=np.asarray(splits, dtype=str),
        group_id=np.asarray(df_manifest["group_id"].tolist(), dtype=str),
        subgroup=np.asarray(df_manifest["subgroup"].tolist(), dtype=str),
        feature_names=np.asarray(FEATURE_NAMES, dtype=str),
        class_names=np.asarray(CLASS_NAMES, dtype=str),
    )

    split_summary = {}
    for sp in ["train", "val", "test"]:
        sub = df_manifest[df_manifest["split"] == sp]
        split_summary[sp] = {
            "total_samples": int(len(sub)),
            "unique_groups": int(sub["group_id"].nunique()),
            "class_counts": {int(k): int(v) for k, v in sub["label"].value_counts().sort_index().items()},
            "drone_subgroups": {
                str(k): int(v)
                for k, v in sub[sub["label"] == 3]["subgroup"].value_counts().sort_index().items()
            },
        }

    summary = {
        "feature_dim": 40,
        "total_samples": int(len(df_manifest)),
        "esc50_stats": esc_stats,
        "drone_stats": drn_stats,
        "splits": split_summary,
        "leakage_checks": {
            "group_disjoint_verified": True,
            "scaler_applied_pre_split": False,
            "synthetic_samples_added": 0,
            "unknown_folder_excluded": True,
            "binary_duplicate_folder_excluded": True,
        },
        "artifacts": {
            "manifest_csv": str(MANIFEST_PATH),
            "features_npz": str(FEATURES_NPZ_PATH),
        },
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + json.dumps(summary, indent=2))
    print(f"\n[SUCCESS] Clean dataset saved to {FEATURES_NPZ_PATH}")
    print(f"[SUCCESS] Provenance manifest saved to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()