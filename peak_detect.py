"""
peak_detect.py - Signal processing and calibration math for the VPX Nudge Calibration Tool.

Provides:
  - PeakDetector:       threshold + cooldown state machine for detecting impulse peaks
  - compute_calibration: pure function deriving VPX nudge config from collected measurements
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional


@dataclass
class Peak:
    timestamp_ms: int
    peak_ax: float       # signed X value at moment of maximum magnitude
    peak_ay: float       # signed Y value at moment of maximum magnitude
    duration_ms: int     # time from peak_start to cooldown end


class _State(Enum):
    IDLE = auto()
    TRACKING = auto()
    BLANKING = auto()


class PeakDetector:
    """
    Detects impulse peaks in a noisy accelerometer/velocity signal.

    State machine:
      IDLE      -> waits for max(|ax|, |ay|) > threshold
      TRACKING  -> records the sample with the highest combined magnitude;
                   when signal first drops below threshold, emits Peak
                   immediately and enters BLANKING
      BLANKING  -> ignores ALL signals for blanking_ms to absorb post-shock
                   ringing/oscillation, then returns to IDLE
    """

    def __init__(self, threshold: float, blanking_ms: int = 1500) -> None:
        self.threshold = threshold
        self.blanking_ms = blanking_ms
        self._state = _State.IDLE
        self._peak_start_ms: int = 0
        self._blanking_start_ms: int = 0
        self._best_magnitude: float = 0.0
        self._best_ax: float = 0.0
        self._best_ay: float = 0.0
        # Sign lock: dominant axis (0=X, 1=Y) and its sign (+1/-1),
        # set on first TRACKING sample to prevent oscillation reversals
        # from hijacking the peak.
        self._dominant_axis: int = 0
        self._dominant_sign: float = 1.0

    def feed(self, timestamp_ms: int, ax: float, ay: float) -> Optional[Peak]:
        """Process one sample. Returns a finalized Peak when ready, None otherwise."""
        magnitude = max(abs(ax), abs(ay))

        if self._state is _State.IDLE:
            if magnitude > self.threshold:
                self._state = _State.TRACKING
                self._peak_start_ms = timestamp_ms
                self._best_magnitude = magnitude
                self._best_ax = ax
                self._best_ay = ay
                # Lock the sign of whichever axis triggered the peak
                if abs(ax) >= abs(ay):
                    self._dominant_axis = 0
                    self._dominant_sign = 1.0 if ax >= 0 else -1.0
                else:
                    self._dominant_axis = 1
                    self._dominant_sign = 1.0 if ay >= 0 else -1.0
                print(f"[cal] Peak TRACKING started: t={timestamp_ms}ms  ax={ax:+.4f}  ay={ay:+.4f}  mag={magnitude:.4f}  thresh={self.threshold:.4f}  lock={'X' if self._dominant_axis == 0 else 'Y'}{'+' if self._dominant_sign > 0 else '-'}")
            return None

        elif self._state is _State.TRACKING:
            if magnitude > self.threshold:
                # Only accept updates that match the locked sign direction
                dom_val = ax if self._dominant_axis == 0 else ay
                same_sign = (dom_val * self._dominant_sign) >= 0
                if magnitude > self._best_magnitude and same_sign:
                    print(f"[cal]   Peak updated: t={timestamp_ms}ms  ax={ax:+.4f}  ay={ay:+.4f}  mag={magnitude:.4f} (was {self._best_magnitude:.4f})")
                    self._best_magnitude = magnitude
                    self._best_ax = ax
                    self._best_ay = ay
                elif magnitude > self._best_magnitude and not same_sign:
                    print(f"[cal]   Rejected reversal: t={timestamp_ms}ms  ax={ax:+.4f}  ay={ay:+.4f}  mag={magnitude:.4f} (sign flipped on {'X' if self._dominant_axis == 0 else 'Y'})")
                return None
            else:
                # Signal dropped — emit peak immediately and start blanking
                peak = Peak(
                    timestamp_ms=self._peak_start_ms,
                    peak_ax=self._best_ax,
                    peak_ay=self._best_ay,
                    duration_ms=timestamp_ms - self._peak_start_ms,
                )
                self._state = _State.BLANKING
                self._blanking_start_ms = timestamp_ms
                self._best_magnitude = 0.0
                self._best_ax = 0.0
                self._best_ay = 0.0
                print(f"[cal] Peak EMITTED: t={peak.timestamp_ms}ms  ax={peak.peak_ax:+.4f}  ay={peak.peak_ay:+.4f}  duration={peak.duration_ms}ms → BLANKING {self.blanking_ms}ms")
                return peak

        else:  # BLANKING — ignore everything until blanking period expires
            if timestamp_ms - self._blanking_start_ms >= self.blanking_ms:
                self._state = _State.IDLE
                print(f"[cal] BLANKING expired, returning to IDLE (t={timestamp_ms}ms)")
            return None

    @property
    def is_blanking(self) -> bool:
        return self._state is _State.BLANKING

    def blanking_remaining_ms(self, timestamp_ms: int) -> int:
        """Return milliseconds remaining in blanking period, or 0 if not blanking."""
        if self._state is not _State.BLANKING:
            return 0
        return max(0, self.blanking_ms - (timestamp_ms - self._blanking_start_ms))

    def reset(self) -> None:
        self._state = _State.IDLE
        self._peak_start_ms = 0
        self._blanking_start_ms = 0
        self._best_magnitude = 0.0
        self._best_ax = 0.0
        self._best_ay = 0.0


# ---------------------------------------------------------------------------
# Calibration computation
# ---------------------------------------------------------------------------

_DEAD_ZONE_CAP = 0.3
_GAIN_CAP = 25.0
_LIMIT_CAP = 100.0


def _apply_dead_zone(raw: float, dz: float) -> float:
    """Subtract dead zone and renormalize to [0, 1] range."""
    if dz >= 1.0:
        return 0.0
    return max(0.0, abs(raw) - dz) / (1.0 - dz)


def compute_calibration(
    noise_samples: list[tuple[float, float]],
    forward_peaks: list[Peak],
    left_peaks: list[Peak],
    right_peaks: list[Peak],
    target_output: float = 3.0,
) -> dict:
    """
    Derive VPX nudge calibration parameters from collected measurements.

    Returns dict with: dead_zone_x/y, gain_x/y, limit_x/y, reversed_x/y,
    orientation_deg, warnings, noise_floor_x/y, debug_lines.
    """
    warnings: list[str] = []
    debug_lines: list[str] = []

    debug_lines.append(f"Noise samples: {len(noise_samples)}")
    debug_lines.append(f"Forward peaks: {len(forward_peaks)}")
    debug_lines.append(f"Left peaks: {len(left_peaks)}")
    debug_lines.append(f"Right peaks: {len(right_peaks)}")

    for i, p in enumerate(forward_peaks):
        debug_lines.append(f"  forward[{i}]: ax={p.peak_ax:+.4f}  ay={p.peak_ay:+.4f}  dur={p.duration_ms}ms")
    for i, p in enumerate(left_peaks):
        debug_lines.append(f"  left[{i}]:    ax={p.peak_ax:+.4f}  ay={p.peak_ay:+.4f}  dur={p.duration_ms}ms")
    for i, p in enumerate(right_peaks):
        debug_lines.append(f"  right[{i}]:   ax={p.peak_ax:+.4f}  ay={p.peak_ay:+.4f}  dur={p.duration_ms}ms")

    # 1. Dead zone
    noise_floor_x = max(abs(s[0]) for s in noise_samples) if noise_samples else 0.0
    noise_floor_y = max(abs(s[1]) for s in noise_samples) if noise_samples else 0.0
    dead_zone_x = min(noise_floor_x * 1.2, _DEAD_ZONE_CAP)
    dead_zone_y = min(noise_floor_y * 1.2, _DEAD_ZONE_CAP)
    debug_lines.append(f"Noise floor: X={noise_floor_x:.4f}  Y={noise_floor_y:.4f}")
    debug_lines.append(f"Dead zone:   X={dead_zone_x:.4f}  Y={dead_zone_y:.4f}")

    # 2. Axis inversion
    mean_left_ax = sum(p.peak_ax for p in left_peaks) / len(left_peaks) if left_peaks else 0.0
    # VPX convention: a left nudge should produce negative X.
    # If the sensor reads positive X for a left nudge, the axis is reversed.
    reversed_x = mean_left_ax > 0.0

    mean_forward_ay = sum(p.peak_ay for p in forward_peaks) / len(forward_peaks) if forward_peaks else 0.0
    reversed_y = mean_forward_ay < 0.0
    debug_lines.append(f"Mean left ax:    {mean_left_ax:+.4f} → reversed_x={reversed_x}")
    debug_lines.append(f"Mean forward ay: {mean_forward_ay:+.4f} → reversed_y={reversed_y}")

    # 3. Orientation angle
    mean_forward_ax = sum(p.peak_ax for p in forward_peaks) / len(forward_peaks) if forward_peaks else 0.0
    orientation_deg = math.degrees(math.atan2(mean_forward_ax, mean_forward_ay))
    debug_lines.append(f"Mean forward ax: {mean_forward_ax:+.4f}  → orientation={orientation_deg:.1f}°")

    # 4. Gain (from directional peaks: scale so medium nudge maps to 1.0)
    all_dir_peaks = list(left_peaks) + list(right_peaks)
    if all_dir_peaks:
        mean_dir_x = sum(_apply_dead_zone(p.peak_ax, dead_zone_x) for p in all_dir_peaks) / len(all_dir_peaks)
    else:
        mean_dir_x = 0.0
    if forward_peaks:
        mean_dir_y = sum(_apply_dead_zone(p.peak_ay, dead_zone_y) for p in forward_peaks) / len(forward_peaks)
    else:
        mean_dir_y = 0.0

    gain_x = min(target_output / mean_dir_x, _GAIN_CAP) if mean_dir_x > 0.0 else _GAIN_CAP
    gain_y = min(target_output / mean_dir_y, _GAIN_CAP) if mean_dir_y > 0.0 else _GAIN_CAP
    debug_lines.append(f"Target output: {target_output}")
    debug_lines.append(f"Mean directional (after DZ): X={mean_dir_x:.4f}  Y={mean_dir_y:.4f}")
    debug_lines.append(f"Gain:    X={gain_x:.4f} ({gain_x*100:.1f}%)  Y={gain_y:.4f} ({gain_y*100:.1f}%)")

    # 5. Limit (headroom above max observed peak)
    all_peaks = list(forward_peaks) + list(left_peaks) + list(right_peaks)
    if all_peaks:
        max_peak_x = max(abs(p.peak_ax) for p in all_peaks)
        max_peak_y = max(abs(p.peak_ay) for p in all_peaks)
    else:
        max_peak_x = 0.0
        max_peak_y = 0.0

    limit_x = min(gain_x * max_peak_x * 1.2, _LIMIT_CAP)
    limit_y = min(gain_y * max_peak_y * 1.2, _LIMIT_CAP)
    debug_lines.append(f"Max peak mag: X={max_peak_x:.4f}  Y={max_peak_y:.4f}")
    debug_lines.append(f"Limit:   X={limit_x:.4f}  Y={limit_y:.4f}")

    # Print debug summary to console
    print("[cal] === Calibration computation ===")
    for line in debug_lines:
        print(f"[cal]   {line}")

    # 6. Validation warnings
    mean_right_ax = sum(p.peak_ax for p in right_peaks) / len(right_peaks) if right_peaks else 0.0
    if left_peaks and right_peaks and (mean_left_ax * mean_right_ax) > 0.0:
        warnings.append("Warning: left and right nudges have same polarity on X axis")

    def _check_monotonic(peaks: list[Peak], direction: str) -> None:
        if len(peaks) < 2:
            return
        magnitudes = [max(abs(p.peak_ax), abs(p.peak_ay)) for p in peaks]
        for i in range(1, len(magnitudes)):
            if magnitudes[i] < magnitudes[i - 1]:
                warnings.append(f"Warning: nudge intensities are not monotonic for {direction}")
                return

    _check_monotonic(forward_peaks, "forward")
    _check_monotonic(left_peaks, "left")
    _check_monotonic(right_peaks, "right")

    return {
        "dead_zone_x": dead_zone_x,
        "dead_zone_y": dead_zone_y,
        "gain_x": gain_x,
        "gain_y": gain_y,
        "limit_x": limit_x,
        "limit_y": limit_y,
        "reversed_x": reversed_x,
        "reversed_y": reversed_y,
        "orientation_deg": orientation_deg,
        "warnings": warnings,
        "noise_floor_x": noise_floor_x,
        "noise_floor_y": noise_floor_y,
        "debug_lines": debug_lines,
    }
