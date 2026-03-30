"""
peak_detect.py - Signal processing and calibration math for the VPX Nudge Calibration Tool.

Provides:
  - PeakDetector:     threshold + cooldown state machine for detecting impulse peaks
  - SlapSaveDetector: detects left-right / right-left two-hit patterns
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


@dataclass
class SlapSavePair:
    peak1: Peak
    peak2: Peak


class _State(Enum):
    IDLE = auto()
    TRACKING = auto()
    COOLDOWN = auto()


class PeakDetector:
    """
    Detects impulse peaks in a noisy accelerometer signal.

    State machine:
      IDLE      -> waits for max(|ax|, |ay|) > threshold
      TRACKING  -> records the sample with the highest combined magnitude,
                   preserving signed ax/ay at that moment
      COOLDOWN  -> waits cooldown_ms after signal drops below threshold;
                   re-enters TRACKING if signal rises again; otherwise emits Peak
    """

    def __init__(self, threshold: float, cooldown_ms: int = 50) -> None:
        self.threshold = threshold
        self.cooldown_ms = cooldown_ms
        self._state = _State.IDLE
        self._peak_start_ms: int = 0
        self._cooldown_start_ms: int = 0
        self._best_magnitude: float = 0.0
        self._best_ax: float = 0.0
        self._best_ay: float = 0.0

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
            return None

        elif self._state is _State.TRACKING:
            if magnitude > self.threshold:
                if magnitude > self._best_magnitude:
                    self._best_magnitude = magnitude
                    self._best_ax = ax
                    self._best_ay = ay
            else:
                self._state = _State.COOLDOWN
                self._cooldown_start_ms = timestamp_ms
            return None

        else:  # COOLDOWN
            if magnitude > self.threshold:
                self._state = _State.TRACKING
                if magnitude > self._best_magnitude:
                    self._best_magnitude = magnitude
                    self._best_ax = ax
                    self._best_ay = ay
                return None

            if timestamp_ms - self._cooldown_start_ms >= self.cooldown_ms:
                peak = Peak(
                    timestamp_ms=self._peak_start_ms,
                    peak_ax=self._best_ax,
                    peak_ay=self._best_ay,
                    duration_ms=timestamp_ms - self._peak_start_ms,
                )
                self._state = _State.IDLE
                self._best_magnitude = 0.0
                self._best_ax = 0.0
                self._best_ay = 0.0
                return peak

            return None

    def reset(self) -> None:
        self._state = _State.IDLE
        self._peak_start_ms = 0
        self._cooldown_start_ms = 0
        self._best_magnitude = 0.0
        self._best_ax = 0.0
        self._best_ay = 0.0


class SlapSaveDetector:
    """
    Detects slap-save patterns: two peaks in quick succession with opposite
    signs on the X axis (left then right, or right then left).
    """

    def __init__(
        self,
        threshold: float,
        cooldown_ms: int = 50,
        max_gap_ms: int = 400,
    ) -> None:
        self._detector = PeakDetector(threshold=threshold, cooldown_ms=cooldown_ms)
        self.max_gap_ms = max_gap_ms
        self._last_peak: Optional[Peak] = None

    def feed(self, timestamp_ms: int, ax: float, ay: float) -> Optional[SlapSavePair]:
        """Process one sample. Returns a SlapSavePair when a two-hit pattern is detected."""
        new_peak = self._detector.feed(timestamp_ms, ax, ay)
        if new_peak is None:
            return None

        if self._last_peak is not None:
            gap_ms = new_peak.timestamp_ms - self._last_peak.timestamp_ms
            opposite_x = (self._last_peak.peak_ax * new_peak.peak_ax) < 0.0
            if gap_ms < self.max_gap_ms and opposite_x:
                result = SlapSavePair(peak1=self._last_peak, peak2=new_peak)
                self._last_peak = None
                return result

        self._last_peak = new_peak
        return None

    def reset(self) -> None:
        self._detector.reset()
        self._last_peak = None


# ---------------------------------------------------------------------------
# Calibration computation
# ---------------------------------------------------------------------------

_DEAD_ZONE_CAP = 0.3
_GAIN_CAP = 5.0
_LIMIT_CAP = 10.0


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
    slap_pairs: list[SlapSavePair],
    target_slap_output: float = 1.0,
) -> dict:
    """
    Derive VPX nudge calibration parameters from collected measurements.

    Returns dict with: dead_zone_x/y, gain_x/y, limit_x/y, reversed_x/y,
    orientation_deg, warnings, noise_floor_x/y, mean_slap_x/y.
    """
    warnings: list[str] = []

    # 1. Dead zone
    noise_floor_x = max(abs(s[0]) for s in noise_samples) if noise_samples else 0.0
    noise_floor_y = max(abs(s[1]) for s in noise_samples) if noise_samples else 0.0
    dead_zone_x = min(noise_floor_x * 1.2, _DEAD_ZONE_CAP)
    dead_zone_y = min(noise_floor_y * 1.2, _DEAD_ZONE_CAP)

    # 2. Axis inversion
    mean_left_ax = sum(p.peak_ax for p in left_peaks) / len(left_peaks) if left_peaks else 0.0
    reversed_x = mean_left_ax > 0.0

    mean_forward_ay = sum(p.peak_ay for p in forward_peaks) / len(forward_peaks) if forward_peaks else 0.0
    reversed_y = mean_forward_ay < 0.0

    # 3. Orientation angle
    mean_forward_ax = sum(p.peak_ax for p in forward_peaks) / len(forward_peaks) if forward_peaks else 0.0
    orientation_deg = math.degrees(math.atan2(mean_forward_ax, mean_forward_ay))

    # 4. Gain (from slap save peaks, per axis)
    all_slap_peaks: list[Peak] = []
    for pair in slap_pairs:
        all_slap_peaks.append(pair.peak1)
        all_slap_peaks.append(pair.peak2)

    if all_slap_peaks:
        mean_slap_x = sum(_apply_dead_zone(p.peak_ax, dead_zone_x) for p in all_slap_peaks) / len(all_slap_peaks)
        mean_slap_y = sum(_apply_dead_zone(p.peak_ay, dead_zone_y) for p in all_slap_peaks) / len(all_slap_peaks)
    else:
        mean_slap_x = 0.0
        mean_slap_y = 0.0

    gain_x = min(target_slap_output / mean_slap_x, _GAIN_CAP) if mean_slap_x > 0.0 else _GAIN_CAP
    gain_y = min(target_slap_output / mean_slap_y, _GAIN_CAP) if mean_slap_y > 0.0 else _GAIN_CAP

    # 5. Limit (headroom above max observed peak)
    all_peaks = list(forward_peaks) + list(left_peaks) + list(right_peaks) + all_slap_peaks
    if all_peaks:
        max_peak_x = max(abs(p.peak_ax) for p in all_peaks)
        max_peak_y = max(abs(p.peak_ay) for p in all_peaks)
    else:
        max_peak_x = 0.0
        max_peak_y = 0.0

    limit_x = min(gain_x * max_peak_x * 1.2, _LIMIT_CAP)
    limit_y = min(gain_y * max_peak_y * 1.2, _LIMIT_CAP)

    # 6. Validation warnings
    mean_right_ax = sum(p.peak_ax for p in right_peaks) / len(right_peaks) if right_peaks else 0.0
    if left_peaks and right_peaks and (mean_left_ax * mean_right_ax) > 0.0:
        warnings.append("Warning: left and right nudges have same polarity on X axis")

    def _check_monotonic(peaks: list[Peak], direction: str) -> None:
        if len(peaks) < 2:
            return
        magnitudes = [max(abs(p.peak_ax), abs(p.peak_ay)) for p in peaks]
        for i in range(1, len(magnitudes)):
            if magnitudes[i] <= magnitudes[i - 1]:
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
        "mean_slap_x": mean_slap_x,
        "mean_slap_y": mean_slap_y,
    }
