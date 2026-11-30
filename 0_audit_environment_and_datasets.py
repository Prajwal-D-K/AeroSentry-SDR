# File: C:\AeroSentry_Final\0_audit_environment_and_datasets.py
# Read-only Phase 0 & Phase 2 Environment and Dataset Discovery Script
# Does NOT modify, delete, or overwrite any existing project files.

import os
import sys
import json
import platform
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(r"C:\AeroSentry_Final")
DATASETS_DIR = ROOT_DIR / "datasets"
REPORT_PATH = ROOT_DIR / "audit_phase0_report.json"

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DATA_EXTS = {".csv", ".mat", ".npz", ".npy", ".json", ".txt"}


def inspect_environment():
    env = {
        "os": platform.platform(),
        "python_version": sys.version,
        "executable": sys.executable,
        "packages": {},
        "gpu_status": {},
    }

    pkg_list = [
        "numpy", "scipy", "pandas", "sklearn", "librosa",
        "soundfile", "PIL", "cv2", "matplotlib", "seaborn",
        "tensorflow", "torch", "onnxruntime", "serial"
    ]
    for pkg in pkg_list:
        try:
            mod = __import__(pkg)
            env["packages"][pkg] = getattr(mod, "__version__", "installed (no __version__)")
        except Exception as e:
            env["packages"][pkg] = f"NOT AVAILABLE ({type(e).__name__})"

    # Check PyTorch CUDA
    try:
        import torch
        env["gpu_status"]["torch_cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            env["gpu_status"]["torch_device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            env["gpu_status"]["torch_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    except Exception as e:
        env["gpu_status"]["torch_error"] = str(e)

    # Check TensorFlow GPU
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        env["gpu_status"]["tf_gpus"] = [str(g) for g in gpus]
    except Exception as e:
        env["gpu_status"]["tf_error"] = str(e)

    return env


def inspect_directory_tree(base_path: Path):
    summary = {
        "exists": base_path.exists(),
        "total_files": 0,
        "total_size_mb": 0.0,
        "extensions": {},
        "subfolders": {},
    }
    if not base_path.exists():
        return summary

    ext_counter = Counter()
    folder_counts = Counter()
    total_bytes = 0

    for root, dirs, files in os.walk(base_path):
        rel = os.path.relpath(root, base_path)
        if files:
            folder_counts[rel] = len(files)
        for fname in files:
            fpath = Path(root) / fname
            ext = fpath.suffix.lower() or "<no_ext>"
            ext_counter[ext] += 1
            try:
                total_bytes += fpath.stat().st_size
            except OSError:
                pass

    summary["total_files"] = sum(ext_counter.values())
    summary["total_size_mb"] = round(total_bytes / (1024 ** 2), 2)
    summary["extensions"] = dict(ext_counter.most_common())
    summary["subfolders"] = dict(sorted(folder_counts.items()))
    return summary


def sample_audio_check(base_path: Path, max_files: int = 15):
    """Checks sample rates, durations, channels, and readability on a small sample."""
    info = {"checked": 0, "failed": 0, "sample_rates": Counter(), "durations_sec": [], "errors": []}
    if not base_path.exists():
        return info

    try:
        import soundfile as sf
    except Exception as e:
        return {"error": f"soundfile unavailable: {e}"}

    wavs = []
    for root, _, files in os.walk(base_path):
        for f in sorted(files):
            if Path(f).suffix.lower() in AUDIO_EXTS:
                wavs.append(Path(root) / f)

    info["total_audio_files_found"] = len(wavs)
    step = max(1, len(wavs) // max_files) if wavs else 1
    for fpath in wavs[::step][:max_files]:
        info["checked"] += 1
        try:
            meta = sf.info(str(fpath))
            info["sample_rates"][meta.samplerate] += 1
            info["durations_sec"].append(round(meta.duration, 3))
        except Exception as e:
            info["failed"] += 1
            info["errors"].append(f"{fpath.name}: {e}")

    info["sample_rates"] = dict(info["sample_rates"])
    if info["durations_sec"]:
        info["duration_min_sec"] = min(info["durations_sec"])
        info["duration_max_sec"] = max(info["durations_sec"])
    del info["durations_sec"]
    return info


def sample_image_check(base_path: Path, max_files: int = 20):
    """Checks image resolutions, color modes, and corruption on a small sample."""
    info = {"checked": 0, "failed": 0, "shapes_modes": Counter(), "errors": []}
    if not base_path.exists():
        return info

    try:
        from PIL import Image
    except Exception as e:
        return {"error": f"PIL unavailable: {e}"}

    imgs = []
    for root, _, files in os.walk(base_path):
        for f in sorted(files):
            if Path(f).suffix.lower() in IMAGE_EXTS:
                imgs.append(Path(root) / f)

    info["total_image_files_found"] = len(imgs)
    step = max(1, len(imgs) // max_files) if imgs else 1
    for fpath in imgs[::step][:max_files]:
        info["checked"] += 1
        try:
            with Image.open(fpath) as im:
                im.verify()
            with Image.open(fpath) as im:
                key = f"{im.size[0]}x{im.size[1]}_{im.mode}"
                info["shapes_modes"][key] += 1
        except Exception as e:
            info["failed"] += 1
            info["errors"].append(f"{fpath.name}: {e}")

    info["shapes_modes"] = dict(info["shapes_modes"])
    return info


def inspect_legacy_npz(npz_path: Path):
    if not npz_path.exists():
        return {"exists": False}
    try:
        import numpy as np
        data = np.load(npz_path)
        out = {"exists": True, "keys": list(data.keys())}
        for k in data.keys():
            arr = data[k]
            out[k] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "nan_count": int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0,
            }
            if k == "y":
                vals, cnts = np.unique(arr, return_counts=True)
                out["class_counts"] = {int(v): int(c) for v, c in zip(vals, cnts)}
        return out
    except Exception as e:
        return {"exists": True, "error": str(e)}


def main():
    print("=" * 72)
    print("AEROSENTRY PHASE 0 & PHASE 2 READ-ONLY AUDIT")
    print("=" * 72)

    report = {
        "root_dir": str(ROOT_DIR),
        "environment": inspect_environment(),
        "root_files": sorted([p.name for p in ROOT_DIR.iterdir()]) if ROOT_DIR.exists() else [],
        "datasets": {},
    }

    for ds_name in ["ESC-50", "DroneAudioDataset", "DIAT-uSAT_dataset"]:
        ds_path = DATASETS_DIR / ds_name
        ds_info = inspect_directory_tree(ds_path)
        if ds_name in ("ESC-50", "DroneAudioDataset"):
            ds_info["audio_sample_check"] = sample_audio_check(ds_path)
        else:
            ds_info["image_sample_check"] = sample_image_check(ds_path)
        report["datasets"][ds_name] = ds_info

    report["legacy_npz"] = inspect_legacy_npz(DATASETS_DIR / "aerosentry_fused_dataset.npz")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print("\n[SAVED] Audit report written to:", REPORT_PATH)


if __name__ == "__main__":
    main()