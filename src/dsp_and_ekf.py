# File: C:\AeroSentry_Final\src\dsp_and_ekf.py
# Verified College EL DSP, True 4-State EKF, Kinematic-Acoustic Fusion & UART Protocol
# Fixes DEF-001, DEF-008, DEF-009, DEF-010, and DEF-013 (regularized linear GCC-PHAT).

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any
import math
import numpy as np

SPEED_OF_SOUND_MPS = 343.0
DEFAULT_SAMPLE_RATE = 16000.0
DEFAULT_MIC_SPACING_M = 0.080  # 8.0 cm linear baseline (Mic 1 = Left, Mic 2 = Right)
MAX_UNALIASED_HZ = 2100.0      # Strictly below c / (2 * 0.08) = 2143.75 Hz (fixes DEF-009)
BLAST_SLEW_THRESHOLD_DB_MS = 30.0
BLAST_CLIP_THRESHOLD_DB_SPL = 119.5


def wrap_angle_rad(angle: float) -> float:
    """Wraps any angle in radians strictly into (-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def crc8_maxim(data: bytes) -> int:
    """Standard 8-bit CRC (poly 0x07) for STM32 <-> Raspberry Pi 4 telemetry integrity."""
    crc = 0x00
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def estimate_gcc_phat_azimuth(
    mic_left: np.ndarray,
    mic_right: np.ndarray,
    fs: float = DEFAULT_SAMPLE_RATE,
    d_mic: float = DEFAULT_MIC_SPACING_M,
    f_min: float = 100.0,
    f_max: float = MAX_UNALIASED_HZ,
    interp_factor: int = 64,
    phat_reg_beta: float = 0.01,
) -> Dict[str, float]:
    """
    Band-limited, noise-floor-regularized linear GCC-PHAT TDOA azimuth estimator
    for a 2x INMP441 linear array.
    Convention:
      - Mic 1 (mic_left) at x = -d/2, Mic 2 (mic_right) at x = +d/2.
      - Azimuth theta = 0 deg is straight ahead (+y); +theta is right (+x); -theta is left (-x).
      - A source at +theta reaches mic_right EARLIER than mic_left by tau = d * sin(theta) / c.
    """
    x_l = np.asarray(mic_left, dtype=np.float64)
    x_r = np.asarray(mic_right, dtype=np.float64)
    if x_l.ndim != 1 or x_r.ndim != 1 or x_l.size != x_r.size or x_l.size < 64:
        raise ValueError("mic_left and mic_right must be equal-length 1D arrays (len >= 64).")
    if not (np.all(np.isfinite(x_l)) and np.all(np.isfinite(x_r))):
        raise ValueError("Audio inputs contain NaN or Inf.")

    # Enforce physical anti-aliasing ceiling automatically (DEF-009)
    f_alias = SPEED_OF_SOUND_MPS / (2.0 * d_mic)
    effective_f_max = min(float(f_max), 0.98 * f_alias)

    n = x_l.size
    n_fft = 2 * n  # 2x zero-padding for linear (non-circular) cross-correlation
    window = np.hanning(n)
    X_l = np.fft.rfft((x_l - np.mean(x_l)) * window, n=n_fft)
    X_r = np.fft.rfft((x_r - np.mean(x_r)) * window, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    # Cross-spectrum conj(X_r) * X_l peaks at lag = +tau * fs when x_l is delayed relative to x_r
    cross = np.conj(X_r) * X_l
    band_mask = ((freqs >= f_min) & (freqs <= effective_f_max)).astype(np.float64)
    band_cross = cross * band_mask

    # Regularized PHAT suppresses empty inter-harmonic noise bins (fixes DEF-013)
    mag = np.abs(band_cross)
    reg = float(phat_reg_beta) * float(np.max(mag)) + 1e-12
    phat = band_cross / (mag + reg)

    n_interp = n_fft * interp_factor
    corr = np.fft.fftshift(np.fft.irfft(phat, n=n_interp))
    lags = (np.arange(n_interp) - (n_interp // 2)) / float(interp_factor)

    max_phys_lag = (d_mic / SPEED_OF_SOUND_MPS) * fs
    search_mask = (lags >= -max_phys_lag) & (lags <= max_phys_lag)
    valid_lags = lags[search_mask]
    valid_corr = corr[search_mask]

    peak_idx = int(np.argmax(valid_corr))
    peak_val = float(valid_corr[peak_idx])
    median_abs = float(np.median(np.abs(valid_corr)) + 1e-12)
    peak_to_median = peak_val / median_abs

    est_lag_samples = float(valid_lags[peak_idx])
    tau_sec = est_lag_samples / fs
    sin_arg = float(np.clip((tau_sec * SPEED_OF_SOUND_MPS) / d_mic, -1.0, 1.0))
    azimuth_rad = float(math.asin(sin_arg))
    azimuth_deg = float(math.degrees(azimuth_rad))

    return {
        "delay_samples": est_lag_samples,
        "delay_sec": tau_sec,
        "azimuth_rad": azimuth_rad,
        "azimuth_deg": azimuth_deg,
        "peak_confidence": peak_to_median,
        "effective_f_max_hz": effective_f_max,
    }


def detect_acoustic_blast(
    pcm_norm: np.ndarray,
    prev_db_spl: float,
    fs: float = DEFAULT_SAMPLE_RATE,
    slew_thresh_db_ms: float = BLAST_SLEW_THRESHOLD_DB_MS,
    clip_thresh_db_spl: float = BLAST_CLIP_THRESHOLD_DB_SPL,
) -> Dict[str, Any]:
    """
    Detects acoustic shockwave / diaphragm overload from normalized [-1, 1] INMP441 PCM.
    Referenced to INMP441 120 dB SPL Acoustic Overload Point (AOP).
    """
    arr = np.asarray(pcm_norm, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Invalid PCM frame for blast detector.")
    rms = float(np.sqrt(np.mean(arr ** 2) + 1e-12))
    curr_db_spl = float(20.0 * math.log10(rms) + 120.0)
    frame_ms = (arr.size / float(fs)) * 1000.0
    slew_db_ms = (curr_db_spl - float(prev_db_spl)) / max(frame_ms, 1e-3)
    blast = bool((slew_db_ms > slew_thresh_db_ms) or (curr_db_spl >= clip_thresh_db_spl))
    return {
        "blast_detected": blast,
        "curr_db_spl": curr_db_spl,
        "slew_db_ms": slew_db_ms,
    }


class ExtendedKalmanFilter2D:
    """
    True 4-State Constant-Velocity Extended Kalman Filter:
      State x = [x_m, y_m, vx_mps, vy_mps]^T
      - Full F P F^T + Q covariance propagation.
      - Analytical bearing Jacobian H_acoust with circular angle wrapping.
      - Joseph-form covariance update for guaranteed symmetry & positive-definiteness.
      - Blast-resilient dynamic acoustic variance switching (R_acoust -> 1e6).
    """

    def __init__(
        self,
        x0: float = 0.0,
        y0: float = 2.0,
        vx0: float = 0.0,
        vy0: float = 0.0,
        process_accel_std: float = 0.6,
        init_pos_var: float = 0.5,
        init_vel_var: float = 1.0,
    ):
        self.x = np.array([x0, y0, vx0, vy0], dtype=np.float64)
        self.P = np.diag([init_pos_var, init_pos_var, init_vel_var, init_vel_var]).astype(np.float64)
        self.sigma_a = float(process_accel_std)

    def predict(self, dt: float) -> np.ndarray:
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(f"dt must be positive finite, got {dt}")
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q = self.sigma_a ** 2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        Q = q * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        return self.x.copy()

    def update_radar_cartesian(
        self,
        meas_x: float,
        meas_y: float,
        pos_std_m: float = 0.12,
        mahalanobis_gate: Optional[float] = 16.0,
    ) -> Dict[str, Any]:
        """Linear Cartesian position update directly from HLK-LD2450 (x_m, y_m)."""
        z = np.array([meas_x, meas_y], dtype=np.float64)
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([pos_std_m ** 2, pos_std_m ** 2]).astype(np.float64)

        y_innov = z - (H @ self.x)
        S = H @ self.P @ H.T + R
        S_inv = np.linalg.inv(S)
        nis = float(y_innov.T @ S_inv @ y_innov)

        if mahalanobis_gate is not None and nis > mahalanobis_gate:
            return {"accepted": False, "nis": nis}

        K = self.P @ H.T @ S_inv
        self.x = self.x + (K @ y_innov)
        I_KH = np.eye(4, dtype=np.float64) - (K @ H)
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return {"accepted": True, "nis": nis}

    def update_acoustic_bearing(
        self,
        meas_az_rad: float,
        bearing_std_rad: float = math.radians(3.5),
        blast_mode: bool = False,
        adaptive_blast_protection: bool = True,
    ) -> Dict[str, Any]:
        """
        Nonlinear EKF bearing update h(x) = atan2(x, y) with analytical Jacobian
        and circular angle innovation wrapping.
        """
        px, py = float(self.x[0]), float(self.x[1])
        r2 = max(px * px + py * py, 1e-4)

        pred_az = math.atan2(px, py)
        innov = wrap_angle_rad(float(meas_az_rad) - pred_az)

        H = np.array([[py / r2, -px / r2, 0.0, 0.0]], dtype=np.float64)

        if blast_mode and adaptive_blast_protection:
            r_var = 1e6
        else:
            r_var = float(bearing_std_rad ** 2)

        R = np.array([[r_var]], dtype=np.float64)
        S = float((H @ self.P @ H.T)[0, 0] + r_var)
        K = (self.P @ H.T) / S

        self.x = self.x + (K[:, 0] * innov)
        I_KH = np.eye(4, dtype=np.float64) - (K @ H)
        self.P = I_KH @ self.P @ I_KH.T + (K @ R @ K.T)
        self.P = 0.5 * (self.P + self.P.T)

        return {
            "innov_deg": math.degrees(innov),
            "kalman_gain_norm": float(np.linalg.norm(K)),
            "r_var": r_var,
        }

    def get_polar_state(self) -> Dict[str, float]:
        px, py, vx, vy = [float(v) for v in self.x]
        rng = math.hypot(px, py)
        az_rad = math.atan2(px, py)
        speed = math.hypot(vx, vy)
        v_radial = (px * vx + py * vy) / max(rng, 1e-4)
        tti = (rng / abs(v_radial)) if v_radial < -0.05 else 99.9
        return {
            "x_m": px,
            "y_m": py,
            "vx_mps": vx,
            "vy_mps": vy,
            "range_m": rng,
            "azimuth_rad": az_rad,
            "azimuth_deg": math.degrees(az_rad),
            "speed_mps": speed,
            "v_radial_mps": v_radial,
            "tti_sec": min(tti, 99.9),
        }


@dataclass
class RadarTarget:
    target_id: int
    valid: bool
    x_m: float
    y_m: float
    v_radial_mps: float

    @property
    def range_m(self) -> float:
        return math.hypot(self.x_m, self.y_m)

    @property
    def azimuth_deg(self) -> float:
        return math.degrees(math.atan2(self.x_m, self.y_m))

    @property
    def tti_sec(self) -> float:
        if self.v_radial_mps < -0.05:
            return min(self.range_m / abs(self.v_radial_mps), 99.9)
        return 99.9


@dataclass
class STM32TelemetryFrame:
    seq: int
    timestamp_ms: int
    radar_targets: List[RadarTarget]
    lidar_range_m: Optional[float]
    lora_friendly_active: bool
    radar_power_on: bool
    fault_flags: int


def parse_stm32_uart_line(line: str) -> STM32TelemetryFrame:
    """
    Parses CRC-8 protected ASCII telemetry from STM32 USART3:
      $AS,<seq>,<ts_ms>,<pwr>,<iff>,<lidar_mm>,<fault>,<t1x>,<t1y>,<t1v>,<t2x>,<t2y>,<t2v>,<t3x>,<t3y>,<t3v>*<HH>
    All positions in mm, velocities in cm/s, lidar_mm < 0 means invalid/out-of-range.
    """
    raw = line.strip()
    if not raw.startswith("$AS,") or "*" not in raw:
        raise ValueError(f"Malformed frame delimiters: {raw!r}")

    payload_str, crc_hex = raw[1:].rsplit("*", 1)
    try:
        rx_crc = int(crc_hex, 16)
    except ValueError as e:
        raise ValueError(f"Invalid CRC hex {crc_hex!r}") from e

    calc_crc = crc8_maxim(payload_str.encode("ascii"))
    if rx_crc != calc_crc:
        raise ValueError(f"CRC mismatch: rx=0x{rx_crc:02X}, calc=0x{calc_crc:02X}")

    parts = payload_str.split(",")
    if len(parts) != 16:
        raise ValueError(f"Expected 16 fields, got {len(parts)}")

    seq = int(parts[1])
    ts_ms = int(parts[2])
    radar_pwr = bool(int(parts[3]))
    lora_iff = bool(int(parts[4]))
    lidar_mm = int(parts[5])
    fault_flags = int(parts[6])

    targets: List[RadarTarget] = []
    for idx in range(3):
        base = 7 + idx * 3
        xm = int(parts[base]) / 1000.0
        ym = int(parts[base + 1]) / 1000.0
        vm = int(parts[base + 2]) / 100.0
        rng = math.hypot(xm, ym)
        valid = 0.15 <= rng <= 8.0
        targets.append(RadarTarget(target_id=idx + 1, valid=valid, x_m=xm, y_m=ym, v_radial_mps=vm))

    lidar_m = (lidar_mm / 1000.0) if 50 <= lidar_mm <= 4000 else None
    return STM32TelemetryFrame(
        seq=seq,
        timestamp_ms=ts_ms,
        radar_targets=targets,
        lidar_range_m=lidar_m,
        lora_friendly_active=lora_iff,
        radar_power_on=radar_pwr,
        fault_flags=fault_flags,
    )


def format_stm32_uart_line(
    seq: int,
    timestamp_ms: int,
    radar_power_on: bool,
    lora_friendly_active: bool,
    lidar_mm: int,
    fault_flags: int,
    targets_mm_cms: List[Tuple[int, int, int]],
) -> str:
    """Formats a CRC-8 protected telemetry frame matching the STM32 firmware."""
    padded = list(targets_mm_cms[:3]) + [(0, 0, 0)] * max(0, 3 - len(targets_mm_cms))
    flat = [str(v) for triple in padded for v in triple]
    payload = ",".join(
        [
            "AS",
            str(int(seq)),
            str(int(timestamp_ms)),
            "1" if radar_power_on else "0",
            "1" if lora_friendly_active else "0",
            str(int(lidar_mm)),
            str(int(fault_flags)),
        ]
        + flat
    )
    crc = crc8_maxim(payload.encode("ascii"))
    return f"${payload}*{crc:02X}\n"


@dataclass
class FusionDecision:
    state: str
    engage_laser: bool
    radar_power_cmd: bool
    pan_cmd_deg: float
    tilt_cmd_deg: float
    bearing_agreement_deg: Optional[float]
    selected_target_id: Optional[int]
    ekf_state: Dict[str, float] = field(default_factory=dict)
    reason: str = ""


class AeroSentryFusionEngine:
    """
    Real College EL Kinematic-Acoustic Fusion & State Machine.
    Uses ONLY quantities physically measurable by 2x INMP441 + HLK-LD2450 + VL53L1X + SX1278.
    """

    def __init__(
        self,
        drone_prob_threshold: float = 0.75,
        max_bearing_disagreement_deg: float = 25.0,
    ):
        self.ekf = ExtendedKalmanFilter2D()
        self.initialized = False
        self.drone_prob_threshold = float(drone_prob_threshold)
        self.max_bearing_disagreement_deg = float(max_bearing_disagreement_deg)

    def select_priority_target(self, targets: List[RadarTarget]) -> Optional[RadarTarget]:
        """Selects highest-priority valid HLK-LD2450 target by lowest TTI, then closest range."""
        valid = [t for t in targets if t.valid]
        if not valid:
            return None
        valid.sort(key=lambda t: (t.tti_sec, t.range_m))
        return valid[0]

    def step(
        self,
        dt: float,
        p_drone: float,
        acoustic_az_deg: float,
        blast_detected: bool,
        telemetry: STM32TelemetryFrame,
    ) -> FusionDecision:
        priority_tgt = self.select_priority_target(telemetry.radar_targets)

        if telemetry.lora_friendly_active:
            return FusionDecision(
                state="FRIENDLY_IFF_HOLD",
                engage_laser=False,
                radar_power_cmd=True,
                pan_cmd_deg=0.0,
                tilt_cmd_deg=15.0,
                bearing_agreement_deg=None,
                selected_target_id=priority_tgt.target_id if priority_tgt else None,
                ekf_state=self.ekf.get_polar_state(),
                reason="Friendly SX1278 IFF token active — hold fire.",
            )

        if p_drone < self.drone_prob_threshold and not blast_detected and priority_tgt is None:
            self.initialized = False
            return FusionDecision(
                state="EMCON_STANDBY",
                engage_laser=False,
                radar_power_cmd=False,
                pan_cmd_deg=0.0,
                tilt_cmd_deg=15.0,
                bearing_agreement_deg=None,
                selected_target_id=None,
                ekf_state=self.ekf.get_polar_state(),
                reason="Passive acoustic watch; radar gated OFF.",
            )

        if priority_tgt is None:
            return FusionDecision(
                state="ACOUSTIC_CUE_RADAR_WAKE",
                engage_laser=False,
                radar_power_cmd=True,
                pan_cmd_deg=float(np.clip(acoustic_az_deg, -60.0, 60.0)),
                tilt_cmd_deg=15.0,
                bearing_agreement_deg=None,
                selected_target_id=None,
                ekf_state=self.ekf.get_polar_state(),
                reason="Acoustic drone cue; awaiting HLK-LD2450 target lock.",
            )

        if not self.initialized:
            self.ekf = ExtendedKalmanFilter2D(x0=priority_tgt.x_m, y0=priority_tgt.y_m)
            self.initialized = True
        else:
            self.ekf.predict(dt)

        self.ekf.update_radar_cartesian(priority_tgt.x_m, priority_tgt.y_m)
        self.ekf.update_acoustic_bearing(
            math.radians(acoustic_az_deg),
            blast_mode=blast_detected,
            adaptive_blast_protection=True,
        )
        polar = self.ekf.get_polar_state()
        pan_cmd = float(np.clip(polar["azimuth_deg"], -60.0, 60.0))

        disagreement_deg = abs(
            math.degrees(
                wrap_angle_rad(math.radians(acoustic_az_deg) - math.radians(priority_tgt.azimuth_deg))
            )
        )

        if blast_detected:
            return FusionDecision(
                state="BLAST_COAST_RADAR",
                engage_laser=True,
                radar_power_cmd=True,
                pan_cmd_deg=pan_cmd,
                tilt_cmd_deg=15.0,
                bearing_agreement_deg=round(disagreement_deg, 2),
                selected_target_id=priority_tgt.target_id,
                ekf_state=polar,
                reason="Acoustic shockwave blanked (R_acoust=1e6); coasting on HLK-LD2450.",
            )

        if p_drone < self.drone_prob_threshold:
            return FusionDecision(
                state="NON_DRONE_REJECTED",
                engage_laser=False,
                radar_power_cmd=True,
                pan_cmd_deg=pan_cmd,
                tilt_cmd_deg=15.0,
                bearing_agreement_deg=round(disagreement_deg, 2),
                selected_target_id=priority_tgt.target_id,
                ekf_state=polar,
                reason=f"Radar target present but acoustic P(Drone)={p_drone:.2f} < threshold.",
            )

        if disagreement_deg > self.max_bearing_disagreement_deg:
            return FusionDecision(
                state="BEARING_MISMATCH_HOLD",
                engage_laser=False,
                radar_power_cmd=True,
                pan_cmd_deg=pan_cmd,
                tilt_cmd_deg=15.0,
                bearing_agreement_deg=round(disagreement_deg, 2),
                selected_target_id=priority_tgt.target_id,
                ekf_state=polar,
                reason=f"Acoustic/radar azimuth mismatch ({disagreement_deg:.1f} deg > {self.max_bearing_disagreement_deg} deg).",
            )

        return FusionDecision(
            state="HOSTILE_TARGET_LOCKED",
            engage_laser=True,
            radar_power_cmd=True,
            pan_cmd_deg=pan_cmd,
            tilt_cmd_deg=15.0,
            bearing_agreement_deg=round(disagreement_deg, 2),
            selected_target_id=priority_tgt.target_id,
            ekf_state=polar,
            reason="Dual-modal kinematic-acoustic lock verified.",
        )