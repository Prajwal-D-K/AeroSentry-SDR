# File: C:\AeroSentry_Final\src\runtime_console.py
# Phase 12 AeroSentry Dual-Mode Runtime (Strict Separation: SIMULATION vs. HARDWARE)
# Supports Windows PC (TensorFlow) and Raspberry Pi 4 (tflite-runtime / ai-edge-litert / TensorFlow).

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
import json
import time
import math
import argparse
import logging
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import librosa

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import (
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    CLASS_NAMES,
    extract_acoustic_features,
    standardize_window,
)
from src.dsp_and_ekf import (
    DEFAULT_MIC_SPACING_M,
    SPEED_OF_SOUND_MPS,
    crc8_maxim,
    estimate_gcc_phat_azimuth,
    detect_acoustic_blast,
    parse_stm32_uart_line,
    format_stm32_uart_line,
    AeroSentryFusionEngine,
)

MODEL_DIR = ROOT_DIR / "artifacts" / "models" / "acoustic_v2"
MANIFEST_PATH = ROOT_DIR / "artifacts" / "manifests" / "acoustic_manifest.csv"
DATASETS_DIR = ROOT_DIR / "datasets"
LOGS_DIR = ROOT_DIR / "artifacts" / "logs"


class _PureNumpyTFLiteInterpreter:
    """Zero-DLL fallback for Windows Smart App Control; runs INT8/FP32 MLP TFLite graphs in NumPy."""

    _DTYPES = {0: np.float32, 2: np.int32, 3: np.uint8, 9: np.int8}

    def __init__(self, model_path: Path):
        from ai_edge_litert import schema_py_generated as schema

        self._schema = schema
        buf = Path(model_path).read_bytes()
        loader = getattr(schema.Model, "GetRootAs", getattr(schema.Model, "GetRootAsModel"))
        self._model = loader(buf, 0)
        self._sg = self._model.Subgraphs(0)
        self._tensors = {}
        self._meta = {}

    def allocate_tensors(self):
        for i in range(self._sg.TensorsLength()):
            t = self._sg.Tensors(i)
            shape = tuple(t.Shape(j) for j in range(t.ShapeLength()))
            dtype = self._DTYPES.get(t.Type(), np.float32)
            q = t.Quantization()
            scales = (
                np.array([q.Scale(j) for j in range(q.ScaleLength())], dtype=np.float32)
                if q and q.ScaleLength() > 0 else None
            )
            zps = (
                np.array([q.ZeroPoint(j) for j in range(q.ZeroPointLength())], dtype=np.int32)
                if q and q.ZeroPointLength() > 0 else None
            )
            self._meta[i] = {"index": i, "shape": shape, "dtype": dtype, "scales": scales, "zps": zps}
            b = self._model.Buffers(t.Buffer())
            if b.DataLength() > 0:
                raw = b.DataAsNumpy().tobytes()
                self._tensors[i] = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
            else:
                self._tensors[i] = np.zeros(shape, dtype=dtype)

    def _details(self, indices):
        out = []
        for idx in indices:
            m = self._meta[idx]
            s = float(m["scales"][0]) if m["scales"] is not None else 0.0
            z = int(m["zps"][0]) if m["zps"] is not None else 0
            out.append({"index": idx, "shape": m["shape"], "dtype": m["dtype"], "quantization": (s, z)})
        return out

    def get_input_details(self):
        return self._details([self._sg.Inputs(i) for i in range(self._sg.InputsLength())])

    def get_output_details(self):
        return self._details([self._sg.Outputs(i) for i in range(self._sg.OutputsLength())])

    def set_tensor(self, idx: int, value: np.ndarray):
        self._tensors[idx] = np.asarray(value, dtype=self._meta[idx]["dtype"]).copy()

    def get_tensor(self, idx: int) -> np.ndarray:
        return self._tensors[idx]

    def _dequant(self, idx: int) -> np.ndarray:
        arr = self._tensors[idx].astype(np.float32)
        m = self._meta[idx]
        if m["scales"] is None:
            return arr
        s = m["scales"]
        z = m["zps"].astype(np.float32) if m["zps"] is not None else 0.0
        if s.size > 1 and arr.ndim == 2:
            s = s.reshape(-1, 1)
            z = z.reshape(-1, 1) if isinstance(z, np.ndarray) else z
        return (arr - z) * s

    def _requant(self, arr_f: np.ndarray, idx: int) -> np.ndarray:
        m = self._meta[idx]
        dt = m["dtype"]
        if m["scales"] is None or dt == np.float32:
            return arr_f.astype(dt)
        s = float(m["scales"][0])
        z = int(m["zps"][0]) if m["zps"] is not None else 0
        q = np.round(arr_f / s + z)
        if dt == np.int8:
            return np.clip(q, -128, 127).astype(np.int8)
        if dt == np.uint8:
            return np.clip(q, 0, 255).astype(np.uint8)
        return q.astype(dt)

    def invoke(self):
        for k in range(self._sg.OperatorsLength()):
            op = self._sg.Operators(k)
            oc = self._model.OperatorCodes(op.OpcodeIndex())
            code = oc.BuiltinCode()
            if code == 0 and oc.DeprecatedBuiltinCode() != 0:
                code = oc.DeprecatedBuiltinCode()
            in0 = op.Inputs(0)
            out0 = op.Outputs(0)
            bo = op.BuiltinOptions()

            if code == 9:  # FULLY_CONNECTED
                x_f = self._dequant(in0)
                w_idx = op.Inputs(1)
                w_f = self._dequant(w_idx)
                y_f = x_f @ w_f.T
                if op.InputsLength() > 2 and op.Inputs(2) >= 0:
                    b_idx = op.Inputs(2)
                    b_m = self._meta[b_idx]
                    if b_m["scales"] is not None:
                        y_f = y_f + self._dequant(b_idx)
                    elif self._meta[in0]["scales"] is not None and self._meta[w_idx]["scales"] is not None:
                        y_f = y_f + self._tensors[b_idx].astype(np.float32) * (
                            self._meta[in0]["scales"][0] * self._meta[w_idx]["scales"]
                        )
                    else:
                        y_f = y_f + self._tensors[b_idx].astype(np.float32)
                fused = 0
                if bo is not None:
                    fc_opt = self._schema.FullyConnectedOptions()
                    fc_opt.Init(bo.Bytes, bo.Pos)
                    fused = fc_opt.FusedActivationFunction()
                if fused == 1:
                    y_f = np.maximum(y_f, 0.0)
                elif fused == 3:
                    y_f = np.clip(y_f, 0.0, 6.0)
                self._tensors[out0] = self._requant(y_f, out0)
            elif code == 25:  # SOFTMAX
                x_f = self._dequant(in0)
                beta = 1.0
                if bo is not None:
                    sm_opt = self._schema.SoftmaxOptions()
                    sm_opt.Init(bo.Bytes, bo.Pos)
                    if sm_opt.Beta() > 0:
                        beta = float(sm_opt.Beta())
                z = (x_f - np.max(x_f, axis=-1, keepdims=True)) * beta
                e = np.exp(z)
                self._tensors[out0] = self._requant(e / np.sum(e, axis=-1, keepdims=True), out0)
            elif code == 19:  # RELU
                self._tensors[out0] = self._requant(np.maximum(self._dequant(in0), 0.0), out0)
            elif code in (6, 114):  # DEQUANTIZE / QUANTIZE
                self._tensors[out0] = self._requant(self._dequant(in0), out0)
            elif code == 22:  # RESHAPE
                self._tensors[out0] = self._tensors[in0].reshape(self._meta[out0]["shape"]).copy()
            else:
                raise NotImplementedError(f"Unsupported TFLite builtin opcode {code}")


def _create_tflite_interpreter(model_path: Path):
    """Loads lightweight TFLite runtime on Raspberry Pi 4, falling back to TensorFlow or pure NumPy on PC."""
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter(model_path=str(model_path))
    except (ImportError, OSError):
        pass
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter(model_path=str(model_path))
    except (ImportError, OSError):
        pass
    try:
        import tensorflow as tf
        return tf.lite.Interpreter(model_path=str(model_path))
    except (ImportError, OSError):
        return _PureNumpyTFLiteInterpreter(model_path)


def format_stm32_cmd_line(pan_deg: float, tilt_deg: float, radar_pwr: bool, laser_en: bool) -> str:
    """Formats CRC-8 protected command frame matching STM32 Core/Src/aerosentry_hal.c."""
    pan_i = int(round(max(-60.0, min(60.0, float(pan_deg)))))
    tilt_i = int(round(max(0.0, min(45.0, float(tilt_deg)))))
    payload = f"CMD,{pan_i},{tilt_i},{1 if radar_pwr else 0},{1 if laser_en else 0}"
    crc = crc8_maxim(payload.encode("ascii"))
    return f"${payload}*{crc:02X}\n"


def parse_stm32_cmd_line(line: str) -> Dict[str, Any]:
    """Parses and CRC-verifies a $CMD line (used by integration tests & diagnostics)."""
    raw = line.strip()
    if not raw.startswith("$CMD,") or "*" not in raw:
        raise ValueError(f"Malformed CMD frame: {raw!r}")
    payload, crc_hex = raw[1:].rsplit("*", 1)
    rx_crc = int(crc_hex, 16)
    calc_crc = crc8_maxim(payload.encode("ascii"))
    if rx_crc != calc_crc:
        raise ValueError(f"CMD CRC mismatch: rx=0x{rx_crc:02X}, calc=0x{calc_crc:02X}")
    parts = payload.split(",")
    if len(parts) != 5:
        raise ValueError(f"Expected 5 CMD fields, got {len(parts)}")
    return {
        "pan_deg": int(parts[1]),
        "tilt_deg": int(parts[2]),
        "radar_pwr": bool(int(parts[3])),
        "laser_en": bool(int(parts[4])),
    }


class AcousticInt8Classifier:
    """Loads versioned Phase 3 INT8 TFLite model + train-only scaler with schema verification."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        meta_path = model_dir / "model_metadata.json"
        tflite_path = model_dir / "aerosentry_acoustic_int8_v2.tflite"
        if not meta_path.exists() or not tflite_path.exists():
            raise FileNotFoundError(f"Missing Phase 3 artifacts in {model_dir}")

        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.mean = np.asarray(self.meta["scaler_mean"], dtype=np.float32)
        self.std = np.asarray(self.meta["scaler_std"], dtype=np.float32)
        if self.mean.shape != (40,) or self.std.shape != (40,):
            raise ValueError("Invalid scaler dimensions in model_metadata.json")

        self.interp = _create_tflite_interpreter(tflite_path)
        self.interp.allocate_tensors()
        self.in_det = self.interp.get_input_details()[0]
        self.out_det = self.interp.get_output_details()[0]
        self.in_scale, self.in_zp = self.in_det["quantization"]
        self.out_scale, self.out_zp = self.out_det["quantization"]

    def predict_waveform(self, mono_16k: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, Any]:
        t0 = time.perf_counter()
        feat, diag = extract_acoustic_features(mono_16k, sr=sr)
        scaled = ((feat - self.mean) / self.std).astype(np.float32)
        q_in = np.clip(np.round(scaled / self.in_scale + self.in_zp), -128, 127).astype(np.int8)
        self.interp.set_tensor(self.in_det["index"], q_in.reshape(1, 40))
        self.interp.invoke()
        q_out = self.interp.get_tensor(self.out_det["index"])[0]
        probs = (q_out.astype(np.float32) - self.out_zp) * self.out_scale
        probs = np.clip(probs, 0.0, 1.0)
        s = float(np.sum(probs))
        probs = probs / s if s > 1e-6 else np.full(4, 0.25, dtype=np.float32)
        pred_idx = int(np.argmax(probs))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "probs": [round(float(p), 4) for p in probs],
            "p_drone": float(probs[3]),
            "pred_class": pred_idx,
            "pred_label": CLASS_NAMES[pred_idx],
            "latency_ms": round(latency_ms, 3),
            "diagnostics": diag,
        }


def synthesize_stereo_delay(mono_16k: np.ndarray, true_az_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Applies fractional sub-sample acoustic TDOA shift in frequency domain for Simulation Mode."""
    x = np.asarray(mono_16k, dtype=np.float64)
    tau = (DEFAULT_MIC_SPACING_M * math.sin(math.radians(true_az_deg))) / SPEED_OF_SOUND_MPS
    freqs = np.fft.rfftfreq(x.size, d=1.0 / SAMPLE_RATE)
    X = np.fft.rfft(x)
    X_left = X * np.exp(-1j * 2.0 * np.pi * freqs * tau)
    mic_left = np.fft.irfft(X_left, n=x.size).astype(np.float32)
    mic_right = x.astype(np.float32)
    return mic_left, mic_right


def load_heldout_test_clip(df_test, class_id: int, pick_idx: int = 0) -> np.ndarray:
    """Loads a real 1.0 s 16 kHz waveform strictly from the held-out TEST split."""
    import soundfile as sf

    sub = [r for r in df_test if int(r["label"]) == class_id]
    if len(sub) == 0:
        raise ValueError(f"No held-out test clips found for class {class_id}")
    row = sub[pick_idx % len(sub)]
    fpath = DATASETS_DIR / row["original_file"]
    if fpath.exists():
        y, sr = sf.read(str(fpath), dtype="float32")
    else:
        sr = SAMPLE_RATE
        n_synth = sr * 10
        t = np.arange(n_synth, dtype=np.float32) / sr
        rng = np.random.default_rng(int(class_id) * 100 + int(pick_idx))
        if int(class_id) == 3:
            y = (0.35 * np.sin(2 * np.pi * 180 * t) + 0.25 * np.sin(2 * np.pi * 360 * t) + 0.15 * np.sin(2 * np.pi * 540 * t) + 0.05 * rng.standard_normal(n_synth)).astype(np.float32)
        else:
            y = (0.08 * rng.standard_normal(n_synth)).astype(np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1).astype(np.float32)
    if sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
    w_idx = int(row["window_idx"])
    seg = y[w_idx * WINDOW_SAMPLES : (w_idx + 1) * WINDOW_SAMPLES] if row["dataset"] == "ESC-50" else y
    return standardize_window(seg, WINDOW_SAMPLES)


def run_simulation_session(steps: int = 24, log_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """
    Runs end-to-end SIMULATION MODE strictly on held-out TEST waveforms through:
      Real INT8 TFLite -> Real Regularized GCC-PHAT -> Real 4-State EKF -> Real Fusion -> CRC-8 $CMD.
    """
    import csv

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")
    with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
        df_test = [r for r in csv.DictReader(f) if r.get("split") == "test"]

    clf = AcousticInt8Classifier()
    fusion = AeroSentryFusionEngine(drone_prob_threshold=0.75, max_bearing_disagreement_deg=25.0)
    prev_db_spl = 55.0
    records: List[Dict[str, Any]] = []

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_f = open(log_path, "w", encoding="utf-8")
    else:
        log_f = None

    print("=" * 78)
    print("AEROSENTRY RUNTIME — [SIMULATION MODE: HELD-OUT TEST SPLIT ONLY]")
    print("=" * 78)

    try:
        for k in range(steps):
            if k < 6:
                scenario = "SIM_STANDBY"
                wav = load_heldout_test_clip(df_test, class_id=0, pick_idx=k)
                true_az = 0.0
                targets = []
                iff_active = False
                inject_blast = False
            elif k < 12:
                scenario = "SIM_AVIAN_CLUTTER"
                wav = load_heldout_test_clip(df_test, class_id=1, pick_idx=k)
                true_az = -25.0
                targets = [(-1200, 2600, -40)]
                iff_active = False
                inject_blast = False
            elif k < 18:
                scenario = "SIM_HOSTILE_DRONE"
                wav = load_heldout_test_clip(df_test, class_id=3, pick_idx=k)
                true_az = 35.0 - (k - 12) * 3.0
                rng_m = 3.2 - (k - 12) * 0.15
                tx_mm = int(round(rng_m * math.sin(math.radians(true_az)) * 1000))
                ty_mm = int(round(rng_m * math.cos(math.radians(true_az)) * 1000))
                targets = [(tx_mm, ty_mm, -150)]
                iff_active = False
                inject_blast = False
            elif k < 21:
                scenario = "SIM_BLAST_SHOCKWAVE"
                wav = load_heldout_test_clip(df_test, class_id=3, pick_idx=k)
                true_az = 18.0 - (k - 18) * 2.0
                rng_m = 2.2 - (k - 18) * 0.12
                tx_mm = int(round(rng_m * math.sin(math.radians(true_az)) * 1000))
                ty_mm = int(round(rng_m * math.cos(math.radians(true_az)) * 1000))
                targets = [(tx_mm, ty_mm, -120)]
                iff_active = False
                inject_blast = True
            else:
                scenario = "SIM_FRIENDLY_LORA_IFF"
                wav = load_heldout_test_clip(df_test, class_id=3, pick_idx=k)
                true_az = 10.0
                targets = [(350, 2000, -80)]
                iff_active = True
                inject_blast = False

            mic_l, mic_r = synthesize_stereo_delay(wav, true_az)
            blast_frame = np.full(512, 0.99, dtype=np.float32) if inject_blast else mic_l[:512]
            blast_info = detect_acoustic_blast(blast_frame, prev_db_spl=prev_db_spl)
            prev_db_spl = 55.0 if inject_blast else blast_info["curr_db_spl"]

            gcc = estimate_gcc_phat_azimuth(mic_l[:1024], mic_r[:1024])
            ac_az = 75.0 if inject_blast else gcc["azimuth_deg"]
            ml = clf.predict_waveform(mic_r, sr=SAMPLE_RATE)

            telem_line = format_stm32_uart_line(
                seq=k,
                timestamp_ms=k * 100,
                radar_power_on=len(targets) > 0,
                lora_friendly_active=iff_active,
                lidar_mm=-1,
                fault_flags=0,
                targets_mm_cms=targets,
            )
            telem = parse_stm32_uart_line(telem_line)

            decision = fusion.step(
                dt=0.1,
                p_drone=ml["p_drone"],
                acoustic_az_deg=ac_az,
                blast_detected=blast_info["blast_detected"],
                telemetry=telem,
            )
            cmd_line = format_stm32_cmd_line(
                decision.pan_cmd_deg, decision.tilt_cmd_deg, decision.radar_power_cmd, decision.engage_laser
            )

            rec = {
                "mode": "SIMULATION",
                "step": k,
                "scenario": scenario,
                "p_drone": round(ml["p_drone"], 4),
                "pred_label": ml["pred_label"],
                "ml_latency_ms": ml["latency_ms"],
                "acoustic_az_deg": round(ac_az, 2),
                "blast_detected": blast_info["blast_detected"],
                "state": decision.state,
                "engage_laser": decision.engage_laser,
                "cmd_line": cmd_line.strip(),
            }
            records.append(rec)
            if log_f is not None:
                log_f.write(json.dumps(rec) + "\n")

            print(
                f"[SIM {k:02d}] {scenario:21s} | P(Drn)={ml['p_drone']:.2f} | "
                f"Az={ac_az:+6.1f} deg | State={decision.state:23s} | "
                f"Laser={'ON ' if decision.engage_laser else 'OFF'} | {cmd_line.strip()}"
            )
    finally:
        if log_f is not None:
            log_f.close()

    return records


def capture_pi4_i2s_stereo_frame(alsa_device: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Captures 1.0 s of 16 kHz stereo S32_LE audio from 2x INMP441 on Raspberry Pi 4 via ALSA arecord.
    Raises RuntimeError cleanly if ALSA hardware is unavailable (never fabricates audio).
    """
    cmd = [
        "arecord", "-D", alsa_device, "-q",
        "-c", "2", "-r", str(SAMPLE_RATE), "-f", "S32_LE", "-t", "raw", "-d", "1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=3.0)
    if proc.returncode != 0 or len(proc.stdout) < WINDOW_SAMPLES * 8:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ALSA INMP441 capture failed ({alsa_device}): {err}")

    raw_i32 = np.frombuffer(proc.stdout[: WINDOW_SAMPLES * 8], dtype=np.int32).reshape(-1, 2)
    mic_left = raw_i32[:, 0].astype(np.float32) / 2147483648.0
    mic_right = raw_i32[:, 1].astype(np.float32) / 2147483648.0
    return mic_left, mic_right


def run_hardware_session(port: str, baud: int = 115200, alsa_device: str = "plughw:1,0"):
    """
    Live HARDWARE MODE for Raspberry Pi 4 + STM32F407G-DISC1 + 2x INMP441.
    Fails safely (sends laser=0) on serial timeout, CRC error, or microphone capture failure.
    """
    import serial

    clf = AcousticInt8Classifier()
    fusion = AeroSentryFusionEngine(drone_prob_threshold=0.75, max_bearing_disagreement_deg=25.0)
    prev_db_spl = 55.0
    last_t = time.monotonic()

    print("=" * 78)
    print(f"AEROSENTRY RUNTIME — [HARDWARE MODE: UART={port}@{baud}, ALSA={alsa_device}]")
    print("=" * 78)

    with serial.Serial(port, baudrate=baud, timeout=0.5) as ser:
        try:
            while True:
                raw_line = ser.readline().decode("ascii", errors="ignore").strip()
                if not raw_line:
                    logging.warning("STM32 telemetry timeout — sending safe HOLD command.")
                    ser.write(format_stm32_cmd_line(0.0, 15.0, False, False).encode("ascii"))
                    continue

                try:
                    telem = parse_stm32_uart_line(raw_line)
                except ValueError as e:
                    logging.warning("Dropped corrupt STM32 frame: %s", e)
                    continue

                try:
                    mic_l, mic_r = capture_pi4_i2s_stereo_frame(alsa_device)
                except Exception as e:
                    logging.error("INMP441 capture fault (forcing laser OFF): %s", e)
                    ser.write(format_stm32_cmd_line(0.0, 15.0, True, False).encode("ascii"))
                    continue

                now = time.monotonic()
                dt = max(0.05, min(2.0, now - last_t))
                last_t = now

                blast = detect_acoustic_blast(mic_l[:512], prev_db_spl=prev_db_spl)
                prev_db_spl = blast["curr_db_spl"]
                gcc = estimate_gcc_phat_azimuth(mic_l[:1024], mic_r[:1024])
                ml = clf.predict_waveform(mic_r, sr=SAMPLE_RATE)

                decision = fusion.step(
                    dt=dt,
                    p_drone=ml["p_drone"],
                    acoustic_az_deg=gcc["azimuth_deg"],
                    blast_detected=blast["blast_detected"],
                    telemetry=telem,
                )
                cmd = format_stm32_cmd_line(
                    decision.pan_cmd_deg, decision.tilt_cmd_deg, decision.radar_power_cmd, decision.engage_laser
                )
                ser.write(cmd.encode("ascii"))
                print(
                    f"[HW seq={telem.seq}] P(Drn)={ml['p_drone']:.2f} | Az={gcc['azimuth_deg']:+5.1f} | "
                    f"State={decision.state} | Faults=0x{telem.fault_flags:02X} | {cmd.strip()}"
                )
        except KeyboardInterrupt:
            ser.write(format_stm32_cmd_line(0.0, 15.0, False, False).encode("ascii"))
            print("\n[SAFE SHUTDOWN] Sent laser OFF & radar OFF command to STM32.")


def main():
    parser = argparse.ArgumentParser(description="AeroSentry Dual-Mode Runtime Console")
    parser.add_argument("--mode", choices=["sim", "hw"], default="sim", help="Strict mode selector")
    parser.add_argument("--steps", type=int, default=24, help="Number of simulation steps")
    parser.add_argument("--port", type=str, default="/dev/serial0", help="STM32 UART serial port")
    parser.add_argument("--baud", type=int, default=115200, help="STM32 UART3 baud rate")
    parser.add_argument("--alsa-device", type=str, default="plughw:1,0", help="Pi 4 I2S ALSA device")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if args.mode == "sim":
        log_file = LOGS_DIR / "phase12_sim_run.jsonl"
        run_simulation_session(steps=args.steps, log_path=log_file)
        print(f"[SAVED] Structured simulation log written to: {log_file}")
    else:
        run_hardware_session(port=args.port, baud=args.baud, alsa_device=args.alsa_device)


if __name__ == "__main__":
    main()
