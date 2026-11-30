# File: C:\AeroSentry_Final\tests\test_phase4_dsp_ekf.py
# Automated Unit, Negative, and Regression Tests for Phase 4 DSP, True 4-State EKF & Fusion

import sys
import math
import unittest
from pathlib import Path
import numpy as np

ROOT_DIR = Path(r"C:\AeroSentry_Final")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dsp_and_ekf import (
    DEFAULT_SAMPLE_RATE,
    DEFAULT_MIC_SPACING_M,
    SPEED_OF_SOUND_MPS,
    wrap_angle_rad,
    estimate_gcc_phat_azimuth,
    detect_acoustic_blast,
    ExtendedKalmanFilter2D,
    parse_stm32_uart_line,
    format_stm32_uart_line,
    AeroSentryFusionEngine,
)


class TestPhase4GCCPHAT(unittest.TestCase):
    def _make_delayed_pair(self, true_deg: float, n: int = 1024):
        rng = np.random.default_rng(42)
        fs = DEFAULT_SAMPLE_RATE
        t = np.arange(n) / fs
        tau = (DEFAULT_MIC_SPACING_M * math.sin(math.radians(true_deg))) / SPEED_OF_SOUND_MPS
        # Rotor harmonic comb within unaliased passband (140 Hz..2000 Hz)
        freqs = np.arange(140.0, 2000.0, 70.0)
        phases = rng.uniform(0.0, 2.0 * np.pi, len(freqs))
        mic_r = np.zeros(n, dtype=np.float64)
        mic_l = np.zeros(n, dtype=np.float64)
        for fk, ph in zip(freqs, phases):
            mic_r += np.cos(2.0 * np.pi * fk * t + ph)
            mic_l += np.cos(2.0 * np.pi * fk * (t - tau) + ph)
        mic_r += rng.normal(0.0, 0.05, n)
        mic_l += rng.normal(0.0, 0.05, n)
        return mic_l, mic_r

    def test_regression_def009_antialiasing_ceiling_enforced(self):
        mic_l, mic_r = self._make_delayed_pair(30.0)
        res = estimate_gcc_phat_azimuth(mic_l, mic_r, f_max=7500.0)
        f_alias = SPEED_OF_SOUND_MPS / (2.0 * DEFAULT_MIC_SPACING_M)
        self.assertLess(res["effective_f_max_hz"], f_alias)

    def test_gcc_phat_accuracy_across_fov(self):
        for true_deg in (-45.0, -20.0, 0.0, 20.0, 45.0):
            mic_l, mic_r = self._make_delayed_pair(true_deg)
            res = estimate_gcc_phat_azimuth(mic_l, mic_r)
            self.assertLess(
                abs(res["azimuth_deg"] - true_deg),
                1.0,
                f"Expected ~{true_deg} deg, got {res['azimuth_deg']:.2f} deg",
            )


class TestPhase4TrueEKF(unittest.TestCase):
    def test_regression_def008_covariance_symmetric_positive_definite(self):
        ekf = ExtendedKalmanFilter2D(x0=1.5, y0=2.0, vx0=-0.2, vy0=-0.3)
        for k in range(30):
            ekf.predict(0.1)
            ekf.update_radar_cartesian(1.5 - 0.02 * k, 2.0 - 0.03 * k)
            ekf.update_acoustic_bearing(math.atan2(1.5 - 0.02 * k, 2.0 - 0.03 * k))
            np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-10)
            eigvals = np.linalg.eigvalsh(ekf.P)
            self.assertTrue(np.all(eigvals > 0.0), f"Non-SPD covariance at step {k}: {eigvals}")

    def test_angle_wrap_around_at_pi_boundary(self):
        self.assertAlmostEqual(wrap_angle_rad(math.radians(179.0) - math.radians(-179.0)), math.radians(-2.0), places=5)
        self.assertAlmostEqual(wrap_angle_rad(math.radians(-179.0) - math.radians(179.0)), math.radians(2.0), places=5)

    def test_fair_blast_benchmark_adaptive_vs_fixed_dual_modal_ekf(self):
        rng = np.random.default_rng(42)
        dt = 0.1
        steps = 60
        true_x = np.linspace(2.5, 0.8, steps)
        true_y = np.linspace(2.5, 1.0, steps)
        true_az = np.arctan2(true_x, true_y)

        ekf_adapt = ExtendedKalmanFilter2D(x0=true_x[0], y0=true_y[0])
        ekf_fixed = ExtendedKalmanFilter2D(x0=true_x[0], y0=true_y[0])

        err_adapt, err_fixed = [], []
        for k in range(steps):
            blast = 25 <= k <= 32
            rx = true_x[k] + rng.normal(0.0, 0.08)
            ry = true_y[k] + rng.normal(0.0, 0.08)
            ac_az = (true_az[k] + math.radians(75.0 if k % 2 == 0 else -75.0)) if blast else (true_az[k] + rng.normal(0.0, math.radians(3.0)))

            ekf_adapt.predict(dt)
            ekf_adapt.update_radar_cartesian(rx, ry)
            ekf_adapt.update_acoustic_bearing(ac_az, blast_mode=blast, adaptive_blast_protection=True)

            ekf_fixed.predict(dt)
            ekf_fixed.update_radar_cartesian(rx, ry)
            ekf_fixed.update_acoustic_bearing(ac_az, blast_mode=blast, adaptive_blast_protection=False)

            err_adapt.append(math.degrees(wrap_angle_rad(ekf_adapt.get_polar_state()["azimuth_rad"] - true_az[k])))
            err_fixed.append(math.degrees(wrap_angle_rad(ekf_fixed.get_polar_state()["azimuth_rad"] - true_az[k])))

        rmse_adapt = float(np.sqrt(np.mean(np.square(err_adapt))))
        rmse_fixed = float(np.sqrt(np.mean(np.square(err_fixed))))
        print(f"\n[FAIR DUAL-MODAL EKF BLAST CHECK] Adaptive RMSE={rmse_adapt:.2f} deg vs Fixed Dual-Modal RMSE={rmse_fixed:.2f} deg")
        self.assertLess(rmse_adapt, rmse_fixed)
        self.assertLess(rmse_adapt, 2.5)


class TestPhase4ProtocolAndFusion(unittest.TestCase):
    def test_uart_roundtrip_and_crc_corruption_rejection(self):
        frame_str = format_stm32_uart_line(
            seq=17,
            timestamp_ms=4250,
            radar_power_on=True,
            lora_friendly_active=False,
            lidar_mm=1850,
            fault_flags=0,
            targets_mm_cms=[(1200, 1800, -110), (-400, 3200, -40)],
        )
        parsed = parse_stm32_uart_line(frame_str)
        self.assertEqual(parsed.seq, 17)
        self.assertAlmostEqual(parsed.lidar_range_m, 1.85, places=3)
        self.assertTrue(parsed.radar_targets[0].valid)
        self.assertFalse(parsed.radar_targets[2].valid)

        # Corrupt one character -> must raise ValueError
        bad_frame = frame_str.replace("1850", "1851")
        with self.assertRaises(ValueError):
            parse_stm32_uart_line(bad_frame)

    def test_fusion_logic_hostile_bird_mismatch_and_iff(self):
        engine = AeroSentryFusionEngine()
        hostile_frame = parse_stm32_uart_line(
            format_stm32_uart_line(1, 100, True, False, 2000, 0, [(1400, 1400, -120)])
        )
        # 1. Hostile drone matching +45 deg bearing -> LOCK
        d_lock = engine.step(0.1, p_drone=0.92, acoustic_az_deg=43.0, blast_detected=False, telemetry=hostile_frame)
        self.assertEqual(d_lock.state, "HOSTILE_TARGET_LOCKED")
        self.assertTrue(d_lock.engage_laser)

        # 2. Bird (low drone prob) -> REJECT
        d_bird = engine.step(0.1, p_drone=0.10, acoustic_az_deg=44.0, blast_detected=False, telemetry=hostile_frame)
        self.assertEqual(d_bird.state, "NON_DRONE_REJECTED")
        self.assertFalse(d_bird.engage_laser)

        # 3. Bearing mismatch (sound at -40 deg, radar at +45 deg) -> HOLD
        d_mis = engine.step(0.1, p_drone=0.93, acoustic_az_deg=-40.0, blast_detected=False, telemetry=hostile_frame)
        self.assertEqual(d_mis.state, "BEARING_MISMATCH_HOLD")
        self.assertFalse(d_mis.engage_laser)

        # 4. Friendly LoRa IFF -> HOLD FIRE
        friendly_frame = parse_stm32_uart_line(
            format_stm32_uart_line(2, 200, True, True, 2000, 0, [(1400, 1400, -120)])
        )
        d_iff = engine.step(0.1, p_drone=0.95, acoustic_az_deg=45.0, blast_detected=False, telemetry=friendly_frame)
        self.assertEqual(d_iff.state, "FRIENDLY_IFF_HOLD")
        self.assertFalse(d_iff.engage_laser)

    def test_blast_detector_triggers_on_shock_step(self):
        quiet = np.full(512, 1e-4, dtype=np.float64)
        loud = np.full(512, 0.98, dtype=np.float64)
        r0 = detect_acoustic_blast(quiet, prev_db_spl=40.0)
        self.assertFalse(r0["blast_detected"])
        r1 = detect_acoustic_blast(loud, prev_db_spl=r0["curr_db_spl"])
        self.assertTrue(r1["blast_detected"])


if __name__ == "__main__":
    unittest.main(verbosity=2)