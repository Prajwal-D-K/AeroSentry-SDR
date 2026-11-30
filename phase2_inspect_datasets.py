# File: C:\AeroSentry_Final\phase2_inspect_datasets.py
# Read-only Phase 2 Deep Acoustic Dataset Audit (ESC-50 + DroneAudioDataset/Multiclass_Drone_Audio)
# Does NOT modify any existing files or datasets.

import os
import re
import json
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

ROOT_DIR = Path(r"C:\AeroSentry_Final")
DATASETS_DIR = ROOT_DIR / "datasets"
ESC_META = DATASETS_DIR / "ESC-50" / "meta" / "esc50.csv"
ESC_AUDIO = DATASETS_DIR / "ESC-50" / "audio"
DRONE_MULTI_DIR = DATASETS_DIR / "DroneAudioDataset" / "Multiclass_Drone_Audio"
OUT_REPORT = ROOT_DIR / "audit_phase2_acoustic_report.json"

ESC_CLASS_MAP = {
    # Class 0: Ambient / Weather
    "wind": 0, "rain": 0, "thunderstorm": 0, "sea_waves": 0, "crackling_fire": 0,
    # Class 1: Biological / Avian
    "chirping_birds": 1, "crow": 1, "rooster": 1, "hen": 1, "insects": 1,
    # Class 2: Machinery / Vehicle
    "engine": 2, "chainsaw": 2, "hand_saw": 2, "vacuum_cleaner": 2, "car_horn": 2,
}


def md5_file(fpath: Path) -> str:
    h = hashlib.md5()
    with open(fpath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_session_key(filename: str) -> str:
    """
    Infers a recording-session grouping key from DroneAudioDataset filenames
    by stripping trailing numeric slice indices (e.g., _000_, _123.wav).
    """
    stem = Path(filename).stem
    # Remove common trailing numeric chunk patterns like _001_, -001, _12
    cleaned = re.sub(r"([_\-]\d+)+_?$", "", stem)
    return cleaned if cleaned else stem


def audit_esc50():
    result = {"exists": ESC_META.exists()}
    if not ESC_META.exists():
        return result

    df = pd.read_csv(ESC_META)
    result["total_rows"] = int(len(df))
    result["columns"] = list(df.columns)

    sub = df[df["category"].isin(ESC_CLASS_MAP.keys())].copy()
    sub["target_class"] = sub["category"].map(ESC_CLASS_MAP)

    missing_files = []
    silent_files = []
    clipped_files = []
    hashes = Counter()
    rms_by_class = {0: [], 1: [], 2: []}

    for _, row in sub.iterrows():
        fpath = ESC_AUDIO / row["filename"]
        if not fpath.exists():
            missing_files.append(row["filename"])
            continue
        hashes[md5_file(fpath)] += 1
        data, sr = sf.read(str(fpath), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        peak = float(np.max(np.abs(data)))
        rms = float(np.sqrt(np.mean(data ** 2) + 1e-12))
        rms_by_class[int(row["target_class"])].append(rms)
        if peak < 1e-4:
            silent_files.append(row["filename"])
        if peak >= 0.999:
            clipped_files.append(row["filename"])

    result["selected_rows"] = int(len(sub))
    result["class_counts"] = {int(k): int(v) for k, v in sub["target_class"].value_counts().sort_index().items()}
    result["unique_src_files"] = int(sub["src_file"].nunique()) if "src_file" in sub.columns else None
    result["fold_distribution"] = {int(k): int(v) for k, v in sub["fold"].value_counts().sort_index().items()} if "fold" in sub.columns else None
    result["missing_audio_count"] = len(missing_files)
    result["duplicate_md5_count"] = int(sum(c - 1 for c in hashes.values() if c > 1))
    result["silent_file_count"] = len(silent_files)
    result["clipped_file_count"] = len(clipped_files)
    result["median_rms_by_class"] = {
        str(c): round(float(np.median(vals)), 5) if vals else None
        for c, vals in rms_by_class.items()
    }
    return result


def audit_drone_multiclass():
    result = {"exists": DRONE_MULTI_DIR.exists(), "subfolders": {}}
    if not DRONE_MULTI_DIR.exists():
        return result

    for sub_name in ["bebop_1", "membo_1", "unknown"]:
        folder = DRONE_MULTI_DIR / sub_name
        wavs = sorted(folder.glob("*.wav")) if folder.exists() else []
        sample_names = [w.name for w in wavs[:10]]
        session_counter = Counter(extract_session_key(w.name) for w in wavs)

        # Check all bebop_1/membo_1 files; sample 600 unknown files for speed
        check_list = wavs if sub_name != "unknown" else wavs[::max(1, len(wavs) // 600)][:600]
        hashes = Counter()
        srs = Counter()
        durs = []
        rms_vals = []
        silent = 0
        clipped = 0
        read_errors = 0

        for w in check_list:
            try:
                hashes[md5_file(w)] += 1
                data, sr = sf.read(str(w), dtype="float32")
                if data.ndim > 1:
                    data = np.mean(data, axis=1)
                srs[int(sr)] += 1
                durs.append(len(data) / float(sr))
                peak = float(np.max(np.abs(data)))
                rms_vals.append(float(np.sqrt(np.mean(data ** 2) + 1e-12)))
                if peak < 1e-4:
                    silent += 1
                if peak >= 0.999:
                    clipped += 1
            except Exception:
                read_errors += 1

        result["subfolders"][sub_name] = {
            "total_wavs": len(wavs),
            "checked_wavs": len(check_list),
            "sample_filenames": sample_names,
            "unique_inferred_sessions": len(session_counter),
            "top_10_session_sizes": session_counter.most_common(10),
            "sample_rates": dict(srs),
            "duration_min_sec": round(min(durs), 4) if durs else None,
            "duration_max_sec": round(max(durs), 4) if durs else None,
            "median_rms": round(float(np.median(rms_vals)), 5) if rms_vals else None,
            "duplicate_md5_in_checked": int(sum(c - 1 for c in hashes.values() if c > 1)),
            "silent_in_checked": silent,
            "clipped_in_checked": clipped,
            "read_errors": read_errors,
        }
    return result


def main():
    print("=" * 72)
    print("AEROSENTRY PHASE 2 — ACOUSTIC DATASET DEEP AUDIT")
    print("=" * 72)

    report = {
        "esc50": audit_esc50(),
        "drone_audio_multiclass": audit_drone_multiclass(),
    }

    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print("\n[SAVED] Phase 2 report written to:", OUT_REPORT)


if __name__ == "__main__":
    main()