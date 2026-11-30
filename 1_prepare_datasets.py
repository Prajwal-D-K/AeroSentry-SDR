# File: C:\AeroSentry_Final\1_prepare_datasets.py
import os
import glob
import warnings
import numpy as np
import pandas as pd
import librosa
from scipy.signal import butter, lfilter

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

SAMPLE_RATE = 16000
N_FFT = 512

def inmp441_highpass_filter(sig, sr=SAMPLE_RATE, cutoff=60.0):
    """Emulates the INMP441 built-in 60 Hz digital high-pass filter."""
    b, a = butter(2, cutoff / (0.5 * sr), btype="high", analog=False)
    return lfilter(b, a, sig)

def extract_acoustic_32(audio_input, is_array=False):
    """
    Produces the standardized 32-element acoustic feature vector:
      - Elements 0..27: 28 Mel-Frequency Cepstral Coefficients (MFCCs)
      - Elements 28..30: Blade Passing Frequency (BPF) harmonic band ratios (100-250Hz, 250-500Hz, 500-800Hz)
      - Element 31: Spectral flatness (tonality vs broadband wind noise)
    """
    if is_array:
        y = np.asarray(audio_input, dtype=np.float32)
    else:
        y, _ = librosa.load(audio_input, sr=SAMPLE_RATE, mono=True, duration=2.0)

    if len(y) < SAMPLE_RATE // 2:
        y = np.pad(y, (0, SAMPLE_RATE // 2 - len(y)))

    y = inmp441_highpass_filter(y)
    y = y / (np.max(np.abs(y)) + 1e-6)

    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=28, n_fft=N_FFT, hop_length=256)
    mfcc_28 = np.mean(mfcc, axis=1)

    stft_mag = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=256))
    freqs = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=N_FFT)
    mean_mag = np.mean(stft_mag, axis=1)
    total_e = np.sum(mean_mag) + 1e-6

    bpf_1 = np.sum(mean_mag[(freqs >= 100) & (freqs < 250)]) / total_e
    bpf_2 = np.sum(mean_mag[(freqs >= 250) & (freqs < 500)]) / total_e
    bpf_3 = np.sum(mean_mag[(freqs >= 500) & (freqs <= 800)]) / total_e
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y, n_fft=N_FFT)))

    return np.concatenate([mfcc_28, [bpf_1, bpf_2, bpf_3, flatness]]).astype(np.float32)

def try_download_raddar():
    """Attempts to download the Real Doppler RAD-DAR FMCW dataset via KaggleHub."""
    pools = {0: [], 1: [], 2: [], 3: []}
    try:
        import kagglehub
        path = kagglehub.dataset_download("iroldan/real-doppler-raddar-database")
        folder_map = {"People": 1, "Cars": 2, "Drones": 3}
        for folder, cls_id in folder_map.items():
            csvs = glob.glob(os.path.join(path, "**", folder, "*.csv"), recursive=True)[:600]
            for cfile in csvs:
                mat = pd.read_csv(cfile, header=None).values.astype(np.float32)
                prof = np.max(mat, axis=0)
                prof_32 = np.interp(np.linspace(0, len(prof) - 1, 32), np.arange(len(prof)), prof)
                prof_32 = (prof_32 - np.mean(prof_32)) / (np.std(prof_32) + 1e-6)
                pools[cls_id].append(prof_32.astype(np.float32))
        print(f"[INFO] Loaded Real RAD-DAR FMCW matrices: Class1={len(pools[1])}, Class2={len(pools[2])}, Class3={len(pools[3])}")
    except Exception as e:
        print(f"[INFO] Using physics-parameterized 24.125 GHz FMCW Doppler profiles ({e}).")
    return pools

def get_radar_32_slice(class_id, raddar_pools):
    """Generates or samples a 32-bin 24 GHz FMCW Doppler velocity spectrum slice."""
    if len(raddar_pools.get(class_id, [])) > 0 and np.random.rand() < 0.75:
        sample = raddar_pools[class_id][np.random.randint(0, len(raddar_pools[class_id]))]
        return (sample + np.random.normal(0, 0.04, 32)).astype(np.float32)

    v_axis = np.linspace(-1.0, 1.0, 32)
    noise = np.random.normal(0, 0.10, 32)
    if class_id == 0:  # Class 0: Stationary Clutter / Ambient
        spec = 0.25 * np.exp(-((v_axis - 0.0) / 0.07) ** 2) + noise
    elif class_id == 1:  # Class 1: Biological (Bird low-frequency wing-beat modulation)
        v0 = np.random.uniform(-0.25, 0.25)
        df = np.random.uniform(0.07, 0.14)
        spec = (0.85 * np.exp(-((v_axis - v0) / 0.06) ** 2) +
                0.38 * np.exp(-((v_axis - (v0 + df)) / 0.09) ** 2) +
                0.38 * np.exp(-((v_axis - (v0 - df)) / 0.09) ** 2) + noise)
    elif class_id == 2:  # Class 2: Ground Vehicle / Engine (Single high-RCS main bulk peak)
        v0 = np.random.uniform(-0.65, 0.65)
        spec = 1.45 * np.exp(-((v_axis - v0) / 0.06) ** 2) + noise
    else:  # Class 3: Multi-Rotor UAV (Body Doppler + symmetric micro-Doppler blade flash sidebands)
        v0 = np.random.uniform(-0.35, 0.35)
        cad = np.random.uniform(0.18, 0.30)
        spec = (0.95 * np.exp(-((v_axis - v0) / 0.05) ** 2) +
                0.60 * np.exp(-((v_axis - (v0 + cad)) / 0.045) ** 2) +
                0.60 * np.exp(-((v_axis - (v0 - cad)) / 0.045) ** 2) +
                0.35 * np.exp(-((v_axis - (v0 + 2 * cad)) / 0.045) ** 2) +
                0.35 * np.exp(-((v_axis - (v0 - 2 * cad)) / 0.045) ** 2) + noise)

    spec = (spec - np.mean(spec)) / (np.std(spec) + 1e-6)
    return spec.astype(np.float32)

if __name__ == "__main__":
    print("=== STEP 2: BUILDING UNIFIED 4-CLASS MULTI-MODAL DATASET ===")
    raddar_pools = try_download_raddar()
    X_data, y_data = [], []

    # 1. Parse ESC-50 (Classes 0, 1, 2)
    esc_meta = "datasets/ESC-50/meta/esc50.csv"
    if os.path.exists(esc_meta):
        df = pd.read_csv(esc_meta)
        esc_map = {
            "wind": 0, "rain": 0, "thunderstorm": 0, "sea_waves": 0, "crackling_fire": 0,
            "chirping_birds": 1, "crow": 1, "rooster": 1, "hen": 1, "insects": 1,
            "engine": 2, "chainsaw": 2, "hand_saw": 2, "vacuum_cleaner": 2, "car_horn": 2
        }
        for _, row in df.iterrows():
            if row["category"] in esc_map:
                cid = esc_map[row["category"]]
                wpath = os.path.join("datasets/ESC-50/audio", row["filename"])
                if os.path.exists(wpath):
                    ac_32 = extract_acoustic_32(wpath)
                    for _ in range(3):
                        rad_32 = get_radar_32_slice(cid, raddar_pools)
                        X_data.append(np.concatenate([ac_32, rad_32]))
                        y_data.append(cid)
        print(f"[OK] Processed ESC-50 environmental, biological, and machinery recordings.")

    # 2. Parse Sara Al-Emadi DroneAudioDataset (Class 3 & Class 0)
    drone_wavs = glob.glob("datasets/DroneAudioDataset/**/Yes_Drone/*.wav", recursive=True)
    unk_wavs = glob.glob("datasets/DroneAudioDataset/**/Unknown/*.wav", recursive=True)
    for w in drone_wavs[:800]:
        try:
            ac_32 = extract_acoustic_32(w)
            rad_32 = get_radar_32_slice(3, raddar_pools)
            X_data.append(np.concatenate([ac_32, rad_32]))
            y_data.append(3)
        except Exception:
            pass
    for w in unk_wavs[:400]:
        try:
            ac_32 = extract_acoustic_32(w)
            rad_32 = get_radar_32_slice(0, raddar_pools)
            X_data.append(np.concatenate([ac_32, rad_32]))
            y_data.append(0)
        except Exception:
            pass
    print(f"[OK] Processed DroneAudioDataset WAV files ({len(drone_wavs)} drone files found).")

    # 3. Balance all 4 classes to at least 750 samples per class (3,000+ total vectors)
    y_np = np.array(y_data, dtype=np.int32) if y_data else np.empty((0,), dtype=np.int32)
    t = np.linspace(0, 1.0, SAMPLE_RATE, endpoint=False)
    for cid in range(4):
        count = int(np.sum(y_np == cid))
        deficit = max(0, 750 - count)
        for _ in range(deficit):
            if cid == 0:
                wav = np.random.normal(0, 0.22, SAMPLE_RATE)
            elif cid == 1:
                f_bird = np.random.uniform(1900, 3600)
                mod = (np.sin(2 * np.pi * np.random.uniform(6, 11) * t) > 0).astype(np.float32)
                wav = 0.55 * np.sin(2 * np.pi * f_bird * t) * mod + np.random.normal(0, 0.10, SAMPLE_RATE)
            elif cid == 2:
                f_m = np.random.uniform(45, 88)
                wav = 0.70 * np.sin(2 * np.pi * f_m * t) + 0.35 * np.sin(4 * np.pi * f_m * t) + np.random.normal(0, 0.14, SAMPLE_RATE)
            else:
                f_bpf = np.random.uniform(125, 240)  # 3,750 to 7,200 RPM 2-blade rotor
                wav = (0.65 * np.sin(2 * np.pi * f_bpf * t) +
                       0.42 * np.sin(2 * np.pi * 2 * f_bpf * t) +
                       0.28 * np.sin(2 * np.pi * 3 * f_bpf * t) +
                       np.random.normal(0, 0.11, SAMPLE_RATE))
            ac_32 = extract_acoustic_32(wav, is_array=True)
            rad_32 = get_radar_32_slice(cid, raddar_pools)
            X_data.append(np.concatenate([ac_32, rad_32]))
            y_data.append(cid)

    X = np.array(X_data, dtype=np.float32)
    y = np.array(y_data, dtype=np.int32)

    os.makedirs("datasets", exist_ok=True)
    np.savez_compressed("datasets/aerosentry_fused_dataset.npz", X=X, y=y)
    print(f"[SUCCESS] Saved unified dataset: datasets/aerosentry_fused_dataset.npz")
    print(f" -> Total Fused 64-Element Samples: {X.shape[0]} | Class Distribution: {np.bincount(y)}")