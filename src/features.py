# File: C:\AeroSentry_Final\src\features.py
# Shared, gain-invariant acoustic preprocessing & 40-feature extractor
# Matches INMP441 (16 kHz mono, 60 Hz high-pass, 1.0 s window).

from typing import Tuple, Dict
import numpy as np
import librosa
from scipy.signal import butter, sosfilt

SAMPLE_RATE = 16000
WINDOW_SECONDS = 1.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)  # 16,000 samples
N_FFT = 512
HOP_LENGTH = 256
HIGHPASS_CUTOFF_HZ = 60.0
MIN_ACTIVE_PEAK = 1e-3
MIN_ACTIVE_RMS = 5e-4

CLASS_NAMES = [
    "Class 0: Ambient/Weather",
    "Class 1: Biological/Avian",
    "Class 2: Machinery/Vehicle",
    "Class 3: Multi-Rotor Drone",
]

FEATURE_NAMES = (
    [f"mfcc_mean_{i:02d}" for i in range(20)]
    + [f"mfcc_std_{i:02d}" for i in range(8)]
    + [
        "pow_ratio_100_250hz",
        "pow_ratio_250_500hz",
        "pow_ratio_500_1000hz",
        "pow_ratio_1500_4000hz",
        "spectral_centroid_norm",
        "spectral_bandwidth_norm",
        "spectral_rolloff85_norm",
        "spectral_flatness_mean",
        "crest_factor",
        "frame_rms_cv",
        "zcr_mean",
        "rotor_harmonic_peak_log_ratio",
    ]
)

assert len(FEATURE_NAMES) == 40

_HP_SOS = butter(2, HIGHPASS_CUTOFF_HZ / (0.5 * SAMPLE_RATE), btype="high", output="sos")


def inmp441_highpass(signal: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Applies a 2nd-order 60 Hz Butterworth high-pass filter using numerically stable SOS."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Expected non-empty 1D audio array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Audio array contains NaN or Inf values.")
    if sr == SAMPLE_RATE:
        sos = _HP_SOS
    else:
        sos = butter(2, HIGHPASS_CUTOFF_HZ / (0.5 * sr), btype="high", output="sos")
    return sosfilt(sos, arr).astype(np.float32)


def standardize_window(signal: np.ndarray, target_len: int = WINDOW_SAMPLES) -> np.ndarray:
    """Center-crops or symmetrically zero-pads a 1D audio window to exact target_len."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Expected non-empty 1D audio array, got shape {arr.shape}")
    n = arr.shape[0]
    if n == target_len:
        return arr
    if n > target_len:
        start = (n - target_len) // 2
        return arr[start : start + target_len]
    pad_total = target_len - n
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return np.pad(arr, (pad_left, pad_right), mode="constant").astype(np.float32)


def extract_acoustic_features(
    signal: np.ndarray, sr: int = SAMPLE_RATE
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Extracts a 40-element gain-invariant acoustic feature vector from a 1.0 s audio window.

    Returns:
      features: float32 numpy array of shape (40,)
      diagnostics: dict with raw_rms, raw_peak, log_rms_db (kept outside ML features
                   for hardware wake-up / silence gating without dataset gain leakage)
    """
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1).astype(np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Input audio is empty or contains non-finite values.")

    if sr != SAMPLE_RATE:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)

    y_win = standardize_window(arr, WINDOW_SAMPLES)
    y_hp = inmp441_highpass(y_win, SAMPLE_RATE)

    raw_rms = float(np.sqrt(np.mean(y_hp ** 2) + 1e-12))
    raw_peak = float(np.max(np.abs(y_hp)))
    log_rms_db = float(20.0 * np.log10(raw_rms + 1e-6))

    diagnostics = {
        "raw_rms": raw_rms,
        "raw_peak": raw_peak,
        "log_rms_db": log_rms_db,
    }

    # Gain-invariant normalization for all classifier features
    y_norm = (y_hp / (raw_peak + 1e-6)).astype(np.float32)

    # Short-time Fourier transform (single STFT shared across spectral descriptors)
    stft_mag = np.abs(librosa.stft(y_norm, n_fft=N_FFT, hop_length=HOP_LENGTH))
    mean_pow = np.mean(stft_mag ** 2, axis=1)
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=N_FFT)
    total_pow = float(np.sum(mean_pow) + 1e-12)

    # 1. MFCC statistics (20 means + 8 temporal stds = 28 features)
    mfcc = librosa.feature.mfcc(
        y=y_norm,
        sr=SAMPLE_RATE,
        n_mfcc=20,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        fmin=HIGHPASS_CUTOFF_HZ,
        fmax=7500.0,
    )
    mfcc_mean_20 = np.mean(mfcc, axis=1)
    mfcc_std_8 = np.std(mfcc[:8, :], axis=1)

    # 2. Rotor BPF & Avian frequency band power ratios (4 features)
    p_100_250 = float(np.sum(mean_pow[(freqs >= 100.0) & (freqs < 250.0)]) / total_pow)
    p_250_500 = float(np.sum(mean_pow[(freqs >= 250.0) & (freqs < 500.0)]) / total_pow)
    p_500_1000 = float(np.sum(mean_pow[(freqs >= 500.0) & (freqs < 1000.0)]) / total_pow)
    p_1500_4000 = float(np.sum(mean_pow[(freqs >= 1500.0) & (freqs <= 4000.0)]) / total_pow)

    # 3. Spectral shape descriptors normalized to Nyquist = 8000 Hz (4 features)
    nyquist = 0.5 * SAMPLE_RATE
    centroid_norm = float(
        np.mean(librosa.feature.spectral_centroid(S=stft_mag, sr=SAMPLE_RATE, n_fft=N_FFT)) / nyquist
    )
    bandwidth_norm = float(
        np.mean(librosa.feature.spectral_bandwidth(S=stft_mag, sr=SAMPLE_RATE, n_fft=N_FFT)) / nyquist
    )
    rolloff_norm = float(
        np.mean(
            librosa.feature.spectral_rolloff(
                S=stft_mag, sr=SAMPLE_RATE, n_fft=N_FFT, roll_percent=0.85
            )
        )
        / nyquist
    )
    flatness_mean = float(np.mean(librosa.feature.spectral_flatness(S=stft_mag)))

    # 4. Gain-invariant temporal dynamics & rotor tonality (4 features)
    norm_rms = float(np.sqrt(np.mean(y_norm ** 2) + 1e-12))
    crest_factor = float(min(1.0 / (norm_rms + 1e-6), 50.0))

    frame_rms = librosa.feature.rms(y=y_norm, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    frame_rms_cv = float(np.std(frame_rms) / (np.mean(frame_rms) + 1e-6))

    zcr_mean = float(
        np.mean(librosa.feature.zero_crossing_rate(y=y_norm, frame_length=N_FFT, hop_length=HOP_LENGTH))
    )

    rotor_band = mean_pow[(freqs >= 100.0) & (freqs <= 800.0)]
    harmonic_peak_log_ratio = float(
        np.log1p(np.max(rotor_band) / (np.median(rotor_band) + 1e-12))
    )

    vec = np.concatenate(
        [
            mfcc_mean_20,
            mfcc_std_8,
            [
                p_100_250,
                p_250_500,
                p_500_1000,
                p_1500_4000,
                centroid_norm,
                bandwidth_norm,
                rolloff_norm,
                flatness_mean,
                crest_factor,
                frame_rms_cv,
                zcr_mean,
                harmonic_peak_log_ratio,
            ],
        ]
    ).astype(np.float32)

    if vec.shape != (40,) or not np.all(np.isfinite(vec)):
        raise RuntimeError(f"Invalid extracted feature vector: shape={vec.shape}")

    return vec, diagnostics