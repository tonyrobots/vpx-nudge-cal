"""
nudge_cal.py — VPX Nudge Calibration Tool

Main pygame application that guides the user through a nudge calibration
sequence, shows real-time sensor visualization, and computes VPX settings.
"""

import collections
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from enum import Enum, auto

import pygame

from devices import InputDevice, _HID_AVAILABLE, enumerate_devices
from peak_detect import (
    PeakDetector,
    Peak,
    compute_calibration,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW_WIDTH = 1000
WINDOW_HEIGHT = 700
FPS = 60

BG_COLOR = (30, 30, 40)
TEXT_COLOR = (220, 220, 220)
ACCENT_COLOR = (100, 180, 255)
BAR_POS_COLOR = (80, 200, 100)
BAR_NEG_COLOR = (200, 80, 80)
PEAK_COLOR = (255, 220, 80)
DIM_COLOR = (120, 120, 130)

REST_DURATION_S = 3.0

# Layout split between top (instructions) and bottom (sensor viz) zones
TOP_ZONE_RATIO = 0.60


# ---------------------------------------------------------------------------
# CalibrationStep
# ---------------------------------------------------------------------------


class CalibrationStep(Enum):
    SELECT_DEVICE = auto()
    SELECT_SENSOR_TYPE = auto()
    SELECT_AXES = auto()
    REST = auto()
    NUDGE_FORWARD = auto()
    NUDGE_LEFT = auto()
    NUDGE_RIGHT = auto()
    RESULTS = auto()


# Step ordering used for advance/go-back navigation
STEP_ORDER = [
    CalibrationStep.SELECT_DEVICE,
    CalibrationStep.SELECT_SENSOR_TYPE,
    CalibrationStep.SELECT_AXES,
    CalibrationStep.REST,
    CalibrationStep.NUDGE_FORWARD,
    CalibrationStep.NUDGE_LEFT,
    CalibrationStep.NUDGE_RIGHT,
    CalibrationStep.RESULTS,
]


# ---------------------------------------------------------------------------
# CalibrationApp
# ---------------------------------------------------------------------------


class CalibrationApp:
    def __init__(self, target_output: float = 3.0, long_test: bool = False):
        self.target_output = target_output
        self.long_test = long_test
        self._num_sub_steps = 3 if long_test else 1

        # --- display ---
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.RESIZABLE)
        pygame.display.set_caption("VPX Nudge Calibration Tool")
        self.clock = pygame.time.Clock()

        # --- fonts (monospace for alignment) ---
        self.font_large = pygame.font.SysFont("monospace", 28)
        self.font_med = pygame.font.SysFont("monospace", 20)
        self.font_small = pygame.font.SysFont("monospace", 15)

        # --- device state ---
        self.devices: list[InputDevice] = []
        self.selected_device: InputDevice | None = None
        self.device_cursor: int = 0  # keyboard highlight index in SELECT_DEVICE

        # --- sensor type ---
        self.sensor_type: str = "Acceleration"  # "Acceleration" or "Velocity"
        self._sensor_type_cursor: int = 0  # 0=Acceleration, 1=Velocity

        # --- axis selection ---
        self.x_axis: str | None = None
        self.y_axis: str | None = None
        self.z_axis: str | None = None
        self._needs_axis_picker: bool = False
        self._axis_pick_slot: int = 0  # 0=X, 1=Y

        # --- waveform history: deque of (timestamp, ax, ay, az) ---
        # 3 seconds of history at 60 fps = 180 samples
        self.waveform: collections.deque = collections.deque(maxlen=180)

        # --- detected peaks for waveform overlay ---
        self.detected_peaks: list[Peak] = []

        # --- last detected peak (for magnitude display) ---
        self._last_peak: Peak | None = None

        # --- calibration data ---
        self.noise_samples: list[tuple[float, float]] = []
        self.forward_peaks: list[Peak] = []
        self.left_peaks: list[Peak] = []
        self.right_peaks: list[Peak] = []
        self.results: dict | None = None

        # --- nudge sub-step tracking (0=gentle, 1=medium, 2=sharp) ---
        self.sub_step: int = 0
        self._current_sub_peaks: list[Peak] = []

        # --- REST timing ---
        self._rest_start: float = 0.0

        # --- peak flash feedback ---
        self._peak_flash_timer: float = 0.0  # seconds remaining
        PEAK_FLASH_DURATION = 0.4
        self._peak_flash_duration = PEAK_FLASH_DURATION

        # --- peak hold: track max absolute value seen per axis ---
        self._peak_hold_x: float = 0.0
        self._peak_hold_y: float = 0.0
        self._peak_hold_z: float = 0.0

        # --- detectors (created when axes are known) ---
        self._peak_detector: PeakDetector | None = None

        # --- results-entry guard (compute once) ---
        self._results_computed: bool = False

        # --- status message shown in bottom bar ---
        self._status_msg: str = ""

        # --- main loop flag ---
        self.running: bool = True

        # --- initial step ---
        self.step: CalibrationStep = CalibrationStep.SELECT_DEVICE

        # Enumerate devices right away
        self._rescan_devices()

    # -----------------------------------------------------------------------
    # Device scanning
    # -----------------------------------------------------------------------

    def _rescan_devices(self) -> None:
        self.devices = enumerate_devices()
        self.device_cursor = min(self.device_cursor, max(0, len(self.devices) - 1))

    # -----------------------------------------------------------------------
    # Main loop
    # -----------------------------------------------------------------------

    def run(self) -> None:
        while self.running:
            dt_ms = self.clock.tick(FPS)
            dt = dt_ms / 1000.0
            self.handle_events()
            self.update(dt)
            self.render()
            pygame.display.flip()

    # -----------------------------------------------------------------------
    # Event handling
    # -----------------------------------------------------------------------

    def handle_events(self) -> None:
        # Pump joystick events even if no other events pending
        pygame.event.pump()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return

            # --- joystick hotplug ---
            if event.type in (pygame.JOYDEVICEADDED, pygame.JOYDEVICEREMOVED):
                self._rescan_devices()
                continue

            # --- window resize ---
            if event.type in (pygame.VIDEORESIZE, pygame.WINDOWRESIZED):
                if event.type == pygame.VIDEORESIZE:
                    self.screen = pygame.display.set_mode((event.w, event.h), pygame.RESIZABLE)
                continue

            if event.type == pygame.KEYDOWN:
                self._handle_keydown(event)

            if event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_mouse(event)

    def _handle_keydown(self, event: pygame.event.Event) -> None:
        key = event.key

        # --- global keys ---
        if key == pygame.K_ESCAPE:
            self.running = False
            return
        if key == pygame.K_BACKSPACE:
            self.go_back()
            return
        if key == pygame.K_r:
            self.retry_step()
            return

        # --- step-specific keys ---
        if self.step == CalibrationStep.SELECT_DEVICE:
            self._keydown_select_device(key)

        elif self.step == CalibrationStep.SELECT_SENSOR_TYPE:
            self._keydown_select_sensor_type(key)

        elif self.step == CalibrationStep.SELECT_AXES:
            self._keydown_select_axes(key)

        elif self.step == CalibrationStep.RESULTS:
            self._keydown_results(key)

        elif self.step in (
            CalibrationStep.NUDGE_FORWARD,
            CalibrationStep.NUDGE_LEFT,
            CalibrationStep.NUDGE_RIGHT,
        ):
            if key in (pygame.K_SPACE, pygame.K_RETURN):
                self._advance_nudge_sub_step()

    def _current_nudge_peaks(self) -> list[Peak]:
        """Return the accumulated direction list (all sub-steps so far)."""
        if self.step == CalibrationStep.NUDGE_FORWARD:
            return self.forward_peaks
        elif self.step == CalibrationStep.NUDGE_LEFT:
            return self.left_peaks
        elif self.step == CalibrationStep.NUDGE_RIGHT:
            return self.right_peaks
        return []

    def _advance_nudge_sub_step(self) -> None:
        """Commit current sub-step peaks and move to next sub-step or next step."""
        if len(self._current_sub_peaks) < 1:
            return
        direction_list = self._current_nudge_peaks()
        direction_list.extend(self._current_sub_peaks)
        self._current_sub_peaks.clear()
        if self.sub_step < self._num_sub_steps - 1:
            self.sub_step += 1
            self._last_peak = None
        else:
            self.sub_step = 0
            self.advance_step()

    def _keydown_select_sensor_type(self, key: int) -> None:
        options = ["Acceleration", "Velocity"]
        if key == pygame.K_UP:
            self._sensor_type_cursor = max(0, self._sensor_type_cursor - 1)
        elif key == pygame.K_DOWN:
            self._sensor_type_cursor = min(len(options) - 1, self._sensor_type_cursor + 1)
        elif key == pygame.K_1:
            self._sensor_type_cursor = 0
            self._confirm_sensor_type()
        elif key == pygame.K_2:
            self._sensor_type_cursor = 1
            self._confirm_sensor_type()
        elif key in (pygame.K_RETURN, pygame.K_SPACE):
            self._confirm_sensor_type()

    def _confirm_sensor_type(self) -> None:
        options = ["Acceleration", "Velocity"]
        self.sensor_type = options[self._sensor_type_cursor]
        self._assign_axes()
        if self._needs_axis_picker:
            self.advance_step()  # goes to SELECT_AXES
        else:
            self.advance_step()  # goes to SELECT_AXES
            self.advance_step()  # skips to REST

    def _assign_axes(self) -> None:
        """Assign x/y/z axes based on device type, sensor type, and axis count."""
        if self.selected_device is None:
            return
        from devices import OpenPinDevDevice
        axis_names = list(self.selected_device.get_axes().keys())
        n = len(axis_names)

        if isinstance(self.selected_device, OpenPinDevDevice):
            if self.sensor_type == "Velocity":
                self.x_axis = "Vel X"
                self.y_axis = "Vel Y"
            else:
                self.x_axis = "Accel X"
                self.y_axis = "Accel Y"
            self.z_axis = None
            self._needs_axis_picker = False

        elif n <= 2:
            # Only 2 axes available — use them regardless of sensor type
            self.x_axis = axis_names[0] if n > 0 else None
            self.y_axis = axis_names[1] if n > 1 else None
            self.z_axis = None
            self._needs_axis_picker = False

        else:
            # 3+ axes on an SDL device: axis ordering is device-specific
            # (e.g. axis 3 might be plunger, not accelerometer data).
            # Default to first two axes but always require user confirmation.
            self.x_axis = axis_names[0]
            self.y_axis = axis_names[1]
            self.z_axis = axis_names[2] if n > 2 else None
            self._needs_axis_picker = True
            print(f"[cal] SDL device has {n} axes — requiring manual axis selection")

    def _keydown_select_device(self, key: int) -> None:
        if key == pygame.K_UP:
            self.device_cursor = max(0, self.device_cursor - 1)
        elif key == pygame.K_DOWN:
            self.device_cursor = min(len(self.devices) - 1, self.device_cursor + 1)
        elif key in (pygame.K_RETURN, pygame.K_SPACE):
            self._select_device_at(self.device_cursor)
        elif key == pygame.K_F5:
            self._rescan_devices()
        # Number shortcuts 1-9
        elif pygame.K_1 <= key <= pygame.K_9:
            idx = key - pygame.K_1
            self._select_device_at(idx)

    def _keydown_results(self, key: int) -> None:
        if key == pygame.K_c:
            self._copy_results()
        elif key == pygame.K_s:
            self._save_results()
        elif key == pygame.K_q:
            self.running = False

    def _handle_mouse(self, event: pygame.event.Event) -> None:
        mx, my = event.pos
        w = self.screen.get_width()

        if self.step == CalibrationStep.SELECT_DEVICE:
            for i, _dev in enumerate(self.devices):
                row_y = 80 + i * 36
                rect = pygame.Rect(20, row_y, w - 40, 32)
                if rect.collidepoint(mx, my):
                    self._select_device_at(i)
                    return

        elif self.step == CalibrationStep.SELECT_SENSOR_TYPE:
            options = ["Acceleration", "Velocity"]
            for i in range(len(options)):
                row_y = 80 + i * 48
                rect = pygame.Rect(18, row_y - 2, w - 36, 42)
                if rect.collidepoint(mx, my):
                    self._sensor_type_cursor = i
                    self._confirm_sensor_type()
                    return

        elif self.step == CalibrationStep.SELECT_AXES:
            if self.selected_device is None:
                return
            axis_names = list(self.selected_device.get_axes().keys())
            for i, name in enumerate(axis_names):
                row_y = 120 + i * 36
                rect = pygame.Rect(20, row_y, w - 40, 32)
                if rect.collidepoint(mx, my):
                    self._pick_axis(name)
                    return

    # -----------------------------------------------------------------------
    # Device selection
    # -----------------------------------------------------------------------

    def _select_device_at(self, idx: int) -> None:
        if not self.devices:
            return
        idx = max(0, min(idx, len(self.devices) - 1))
        self.device_cursor = idx
        self.selected_device = self.devices[idx]
        # Axis assignment deferred until sensor type is chosen in SELECT_SENSOR_TYPE
        self.advance_step()

    # -----------------------------------------------------------------------
    # Update
    # -----------------------------------------------------------------------

    def update(self, dt: float) -> None:
        # Always update device state so axes stay current
        if self.selected_device is not None:
            self.selected_device.update()
            self._append_waveform()

        # Decrement peak flash timer
        if self._peak_flash_timer > 0:
            self._peak_flash_timer = max(0.0, self._peak_flash_timer - dt)

        # Step-specific update
        if self.step == CalibrationStep.REST:
            self._update_rest(dt)
        elif self.step in (
            CalibrationStep.NUDGE_FORWARD,
            CalibrationStep.NUDGE_LEFT,
            CalibrationStep.NUDGE_RIGHT,
        ):
            self._update_nudge()
        elif self.step == CalibrationStep.RESULTS:
            self._update_results()

    def _append_waveform(self) -> None:
        if self.selected_device is None:
            return
        ax = self._read_axis(self.x_axis)
        ay = self._read_axis(self.y_axis)
        az = self._read_axis(self.z_axis)
        self.waveform.append((time.monotonic(), ax, ay, az))
        # Update peak hold
        self._peak_hold_x = max(self._peak_hold_x, abs(ax))
        self._peak_hold_y = max(self._peak_hold_y, abs(ay))
        self._peak_hold_z = max(self._peak_hold_z, abs(az))

    def _read_axis(self, axis_name: str | None) -> float:
        if axis_name is None or self.selected_device is None:
            return 0.0
        return self.selected_device.get_axes().get(axis_name, 0.0)

    def _update_rest(self, dt: float) -> None:
        elapsed = time.monotonic() - self._rest_start
        ax = self._read_axis(self.x_axis)
        ay = self._read_axis(self.y_axis)
        self.noise_samples.append((ax, ay))

        if elapsed >= REST_DURATION_S:
            all_noise = [abs(v) for pair in self.noise_samples for v in pair]
            noise_peak = max(all_noise) if all_noise else 0.01
            threshold = max(noise_peak * 8, 0.02)
            print(f"[cal] REST complete: {len(self.noise_samples)} samples, noise_peak={noise_peak:.4f}, threshold={threshold:.4f}")
            print(f"[cal] Selected axes: X={self.x_axis}  Y={self.y_axis}  Z={self.z_axis}")
            print(f"[cal] Sensor type: {self.sensor_type}")
            print(f"[cal] Device: {self.selected_device.name if self.selected_device else 'None'}")
            self._peak_detector = PeakDetector(threshold=threshold)
            self.advance_step()

    def _update_nudge(self) -> None:
        if self._peak_detector is None:
            return
        ax = self._read_axis(self.x_axis)
        ay = self._read_axis(self.y_axis)
        peak = self._peak_detector.feed(int(time.monotonic() * 1000), ax, ay)
        if peak is not None:
            self._store_peak(peak)
            self._last_peak = peak
            self._peak_flash_timer = self._peak_flash_duration

    def _store_peak(self, peak: Peak) -> None:
        # Keep only the strongest peak per sub-step (replace if new one is bigger)
        mag = max(abs(peak.peak_ax), abs(peak.peak_ay))
        if self._current_sub_peaks:
            best = self._current_sub_peaks[0]
            best_mag = max(abs(best.peak_ax), abs(best.peak_ay))
            if mag > best_mag:
                print(f"[cal] Replacing sub-step peak (mag {best_mag:.4f} → {mag:.4f})")
                self._current_sub_peaks[0] = peak
            else:
                print(f"[cal] Ignoring weaker peak (mag {mag:.4f} < best {best_mag:.4f})")
        else:
            self._current_sub_peaks.append(peak)
        # Always add to waveform overlay list
        self.detected_peaks.append(peak)

    def _update_results(self) -> None:
        if not self._results_computed:
            self._results_computed = True
            try:
                self.results = compute_calibration(
                    noise_samples=self.noise_samples,
                    forward_peaks=self.forward_peaks,
                    left_peaks=self.left_peaks,
                    right_peaks=self.right_peaks,
                    target_output=self.target_output,
                )
            except Exception as exc:
                self.results = {"error": str(exc)}

    # -----------------------------------------------------------------------
    # Navigation
    # -----------------------------------------------------------------------

    def advance_step(self) -> None:
        idx = STEP_ORDER.index(self.step)
        if idx < len(STEP_ORDER) - 1:
            self.step = STEP_ORDER[idx + 1]
            self._on_step_enter()

    def go_back(self) -> None:
        idx = STEP_ORDER.index(self.step)
        if idx > 0:
            self._clear_step_data(self.step)
            self.step = STEP_ORDER[idx - 1]
            self._clear_step_data(self.step)
            self._on_step_enter()

    def retry_step(self) -> None:
        self._clear_step_data(self.step)
        self._on_step_enter()

    def _on_step_enter(self) -> None:
        if self.step == CalibrationStep.REST:
            self._rest_start = time.monotonic()
            self.noise_samples.clear()
        elif self.step == CalibrationStep.RESULTS:
            self._results_computed = False
            self.results = None
        elif self.step in (
            CalibrationStep.NUDGE_FORWARD,
            CalibrationStep.NUDGE_LEFT,
            CalibrationStep.NUDGE_RIGHT,
        ):
            self.sub_step = 0
            self._current_sub_peaks.clear()
            self._peak_hold_x = 0.0
            self._peak_hold_y = 0.0
            self._peak_hold_z = 0.0
        self._last_peak = None

    def _clear_step_data(self, step: CalibrationStep) -> None:
        if step == CalibrationStep.SELECT_SENSOR_TYPE:
            self.sensor_type = "Acceleration"
            self._sensor_type_cursor = 0
            self.x_axis = None
            self.y_axis = None
            self.z_axis = None
            self._needs_axis_picker = False
        elif step == CalibrationStep.SELECT_AXES:
            self._axis_pick_slot = 0
            self._assign_axes()  # restore smart defaults
        elif step == CalibrationStep.REST:
            self.noise_samples.clear()
            self._rest_start = time.monotonic()
        elif step == CalibrationStep.NUDGE_FORWARD:
            self.forward_peaks.clear()
            self._current_sub_peaks.clear()
            self.sub_step = 0
        elif step == CalibrationStep.NUDGE_LEFT:
            self.left_peaks.clear()
            self._current_sub_peaks.clear()
            self.sub_step = 0
        elif step == CalibrationStep.NUDGE_RIGHT:
            self.right_peaks.clear()
            self._current_sub_peaks.clear()
            self.sub_step = 0
        elif step == CalibrationStep.RESULTS:
            self.results = None
            self._results_computed = False

    # -----------------------------------------------------------------------
    # Render
    # -----------------------------------------------------------------------

    def render(self) -> None:
        w = self.screen.get_width()
        h = self.screen.get_height()
        self.screen.fill(BG_COLOR)

        top_h = int(h * TOP_ZONE_RATIO)
        bot_y = top_h
        bot_h = h - top_h

        # Divider line between zones
        pygame.draw.line(self.screen, DIM_COLOR, (0, bot_y), (w, bot_y), 1)

        # Top zone: step-specific content
        top_clip = pygame.Rect(0, 0, w, top_h)
        self.screen.set_clip(top_clip)
        self._render_top_zone(top_h)
        self.screen.set_clip(None)

        # Bottom zone: sensor visualization
        bot_clip = pygame.Rect(0, bot_y, w, bot_h)
        self.screen.set_clip(bot_clip)
        self._render_bottom_zone(bot_y, bot_h)
        self.screen.set_clip(None)

        # Status message overlay (bottom of screen)
        if self._status_msg:
            surf = self.font_small.render(self._status_msg, True, PEAK_COLOR)
            self.screen.blit(surf, (10, h - 20))

    # --- Top zone dispatch ---

    def _render_top_zone(self, top_h: int) -> None:
        dispatch = {
            CalibrationStep.SELECT_DEVICE: self._render_select_device,
            CalibrationStep.SELECT_SENSOR_TYPE: self._render_select_sensor_type,
            CalibrationStep.SELECT_AXES: self._render_select_axes,
            CalibrationStep.REST: self._render_rest,
            CalibrationStep.NUDGE_FORWARD: self._render_nudge,
            CalibrationStep.NUDGE_LEFT: self._render_nudge,
            CalibrationStep.NUDGE_RIGHT: self._render_nudge,
            CalibrationStep.RESULTS: self._render_results,
        }
        fn = dispatch.get(self.step)
        if fn:
            fn(top_h)

    # --- SELECT_DEVICE ---

    def _render_select_device(self, top_h: int) -> None:
        w = self.screen.get_width()
        self._draw_title("Select Input Device")

        if not self.devices:
            msg = self.font_med.render("No devices found. Press [F5] to rescan.", True, PEAK_COLOR)
            self.screen.blit(msg, (20, 80))
        else:
            for i, dev in enumerate(self.devices):
                row_y = 80 + i * 36
                is_hover = i == self.device_cursor
                color = ACCENT_COLOR if is_hover else TEXT_COLOR
                bg_rect = pygame.Rect(18, row_y - 2, w - 36, 32)
                if is_hover:
                    pygame.draw.rect(self.screen, (50, 60, 80), bg_rect, border_radius=4)
                label = f"  {i + 1}. {dev.name}"
                surf = self.font_med.render(label, True, color)
                self.screen.blit(surf, (22, row_y + 4))

        if not _HID_AVAILABLE:
            note = self.font_small.render(
                "(hidapi not installed — OpenPinDev support disabled)", True, DIM_COLOR
            )
            self.screen.blit(note, (20, top_h - note.get_height() - 28))

        hint = "[↑/↓] Navigate  [Enter] Select  [F5] Rescan  [ESC] Quit"
        self._draw_hint(hint, top_h)

    # --- SELECT_SENSOR_TYPE ---

    def _render_select_sensor_type(self, top_h: int) -> None:
        w = self.screen.get_width()
        self._draw_title("Sensor Type")

        options = ["Acceleration", "Velocity"]
        descriptions = [
            "Default for most accelerometers",
            "Used by OpenPinDev / Pinscape",
        ]

        for i, (opt, desc) in enumerate(zip(options, descriptions)):
            row_y = 80 + i * 48
            is_hover = i == self._sensor_type_cursor
            color = ACCENT_COLOR if is_hover else TEXT_COLOR
            bg_rect = pygame.Rect(18, row_y - 2, w - 36, 42)
            if is_hover:
                pygame.draw.rect(self.screen, (50, 60, 80), bg_rect, border_radius=4)
            label = f"  {i + 1}. {opt}"
            surf = self.font_med.render(label, True, color)
            self.screen.blit(surf, (22, row_y + 4))
            desc_surf = self.font_small.render(f"       {desc}", True, DIM_COLOR)
            self.screen.blit(desc_surf, (22, row_y + 26))

        hint = "[↑/↓] Navigate  [1/2] Quick select  [Enter] Confirm  [Backspace] Back"
        self._draw_hint(hint, top_h)

    # --- SELECT_AXES ---

    def _render_select_axes(self, top_h: int) -> None:
        w = self.screen.get_width()
        self._draw_title("Confirm Axes")

        if self.selected_device is None:
            return

        # Show current X/Y assignments prominently
        x_label = self.x_axis if self.x_axis else "(none)"
        y_label = self.y_axis if self.y_axis else "(none)"
        x_surf = self.font_med.render(f"X axis: {x_label}  \u2713", True, BAR_POS_COLOR)
        y_surf = self.font_med.render(f"Y axis: {y_label}  \u2713", True, BAR_POS_COLOR)
        self.screen.blit(x_surf, (20, 44))
        self.screen.blit(y_surf, (20, 68))

        # Instruction line
        instr = self.font_small.render(
            "Defaults look correct? [Enter] to continue, or click/press number to change",
            True, DIM_COLOR,
        )
        self.screen.blit(instr, (20, 96))

        # Axis list with live value bars
        axis_names = list(self.selected_device.get_axes().keys())
        bar_w = int((w - 200) * 0.5)
        bar_h = 16

        slot_labels = ["(picking X)", "(picking Y)"]
        picking_hint = slot_labels[self._axis_pick_slot] if self.x_axis and self.y_axis is None else ""

        for i, name in enumerate(axis_names):
            row_y = 120 + i * 36
            val = self._read_axis(name)

            # Highlight rows matching current X or Y selection
            is_x = name == self.x_axis
            is_y = name == self.y_axis
            if is_x or is_y:
                bg_rect = pygame.Rect(18, row_y - 2, w - 36, 32)
                pygame.draw.rect(self.screen, (40, 60, 50), bg_rect, border_radius=4)

            num_surf = self.font_small.render(f"{i + 1}.", True, DIM_COLOR)
            self.screen.blit(num_surf, (20, row_y + 2))

            name_color = BAR_POS_COLOR if (is_x or is_y) else TEXT_COLOR
            tag = "  [X]" if is_x else ("  [Y]" if is_y else "")
            name_surf = self.font_small.render(f"{name}{tag}", True, name_color)
            self.screen.blit(name_surf, (42, row_y + 2))

            self._draw_axis_bar(160, row_y, bar_w, bar_h, val)

            val_surf = self.font_small.render(f"{val:+.3f}", True, TEXT_COLOR)
            self.screen.blit(val_surf, (160 + bar_w + 8, row_y + 2))

        if picking_hint:
            ph_surf = self.font_small.render(picking_hint, True, PEAK_COLOR)
            self.screen.blit(ph_surf, (20, 120 + len(axis_names) * 36 + 4))

        hint_parts = "[Enter/Space] Confirm"
        if axis_names:
            hint_parts += "  [1-9] Reassign axes"
        hint_parts += "  [Backspace] Back"
        self._draw_hint(hint_parts, top_h)

    def _keydown_select_axes(self, key: int) -> None:
        if self.selected_device is None:
            return
        axis_names = list(self.selected_device.get_axes().keys())
        if key in (pygame.K_RETURN, pygame.K_SPACE):
            # Confirm current selection and advance
            if self.x_axis and self.y_axis:
                self.advance_step()
        elif pygame.K_1 <= key <= pygame.K_9:
            idx = key - pygame.K_1
            if idx < len(axis_names):
                self._pick_axis(axis_names[idx])

    def _pick_axis(self, axis_name: str) -> None:
        if self._axis_pick_slot == 0:
            self.x_axis = axis_name
            self._axis_pick_slot = 1
        elif self._axis_pick_slot == 1:
            if axis_name == self.x_axis:
                self._status_msg = "Y axis must differ from X axis"
                return
            self.y_axis = axis_name
            # Auto-pick Z as first axis not used by X or Y
            if self.selected_device:
                self.z_axis = None
                for name in self.selected_device.get_axes():
                    if name not in (self.x_axis, self.y_axis):
                        self.z_axis = name
                        break
            self._axis_pick_slot = 0  # reset for potential re-pick

    # --- REST ---

    def _render_rest(self, top_h: int) -> None:
        w = self.screen.get_width()
        self._draw_title("Measuring Noise Floor")

        msg = self.font_med.render("Keep hands off the table!", True, PEAK_COLOR)
        self.screen.blit(msg, (20, 60))

        elapsed = time.monotonic() - self._rest_start
        progress = min(elapsed / REST_DURATION_S, 1.0)

        bar_x, bar_y, bar_w, bar_h = 40, 100, w - 80, 28
        pygame.draw.rect(self.screen, (60, 60, 70), pygame.Rect(bar_x, bar_y, bar_w, bar_h), border_radius=5)
        fill_w = int(bar_w * progress)
        if fill_w > 0:
            pygame.draw.rect(self.screen, ACCENT_COLOR, pygame.Rect(bar_x, bar_y, fill_w, bar_h), border_radius=5)
        pygame.draw.rect(self.screen, DIM_COLOR, pygame.Rect(bar_x, bar_y, bar_w, bar_h), 1, border_radius=5)

        remaining = max(0.0, REST_DURATION_S - elapsed)
        countdown = self.font_med.render(f"{remaining:.1f}s", True, TEXT_COLOR)
        self.screen.blit(countdown, (bar_x + bar_w // 2 - countdown.get_width() // 2, bar_y + 4))

        sample_info = self.font_small.render(f"Samples collected: {len(self.noise_samples)}", True, DIM_COLOR)
        self.screen.blit(sample_info, (20, 150))

    # --- NUDGE_FORWARD/LEFT/RIGHT ---

    def _render_nudge(self, top_h: int) -> None:
        w = self.screen.get_width()
        h = self.screen.get_height()
        step_titles = {
            CalibrationStep.NUDGE_FORWARD: "Nudge FORWARD (push straight toward the screen)",
            CalibrationStep.NUDGE_LEFT: "Nudge from the LEFT (push toward the right)",
            CalibrationStep.NUDGE_RIGHT: "Nudge from the RIGHT (push toward the left)",
        }
        title = step_titles.get(self.step, "Nudge")

        # Determine blanking state
        is_blanking = self._peak_detector is not None and self._peak_detector.is_blanking
        now_ms = int(time.monotonic() * 1000)

        # Background color: red=blanking, green=ready
        if is_blanking:
            bg_color = (80, 10, 10)
        else:
            bg_color = (10, 60, 10)
        pygame.draw.rect(self.screen, bg_color, pygame.Rect(0, 0, w, top_h))

        self._draw_title(title)

        # Flash overlay when a peak just arrived
        if self._peak_flash_timer > 0:
            alpha = int(180 * (self._peak_flash_timer / self._peak_flash_duration))
            flash_surf = pygame.Surface((w, top_h), pygame.SRCALPHA)
            flash_surf.fill((255, 220, 80, alpha))
            self.screen.blit(flash_surf, (0, 0))

        # Big WAIT / GO indicator
        font_status = pygame.font.SysFont("monospace", 52, bold=True)
        if is_blanking:
            remaining = self._peak_detector.blanking_remaining_ms(now_ms)
            status_text = f"WAIT  ({remaining / 1000:.1f}s)"
            status_color = (255, 80, 80)
        else:
            status_text = "NUDGE NOW"
            status_color = (80, 255, 80)
        status_surf = font_status.render(status_text, True, status_color)
        status_x = w // 2 - status_surf.get_width() // 2
        status_y = top_h // 2 - status_surf.get_height() // 2
        self.screen.blit(status_surf, (status_x, status_y))

        # Sub-step label
        if self.long_test:
            sub_labels = ["Gently", "Medium", "Sharply!"]
            sub_colors = [TEXT_COLOR, ACCENT_COLOR, PEAK_COLOR]
            sub_sizes  = [20, 22, 26]
        else:
            sub_labels = ["Average nudge"]
            sub_colors = [ACCENT_COLOR]
            sub_sizes  = [22]
        sub_label = sub_labels[self.sub_step]
        sub_color = sub_colors[self.sub_step]
        sub_font = pygame.font.SysFont("monospace", sub_sizes[self.sub_step])
        sub_surf = sub_font.render(sub_label, True, sub_color)
        self.screen.blit(sub_surf, (20, 50))

        # Progress dots (long test only)
        dot_y = 88
        dot_r = 7
        dot_gap = 22
        if self.long_test:
            dot_x = 20
            for i in range(self._num_sub_steps):
                cx = dot_x + i * dot_gap + dot_r
                if i < self.sub_step:
                    pygame.draw.circle(self.screen, BAR_POS_COLOR, (cx, dot_y), dot_r)
                elif i == self.sub_step:
                    pygame.draw.circle(self.screen, ACCENT_COLOR, (cx, dot_y), dot_r)
                    pygame.draw.circle(self.screen, ACCENT_COLOR, (cx, dot_y), dot_r, 2)
                else:
                    pygame.draw.circle(self.screen, DIM_COLOR, (cx, dot_y), dot_r, 2)

        # Peak count for current sub-step
        sub_count = len(self._current_sub_peaks)
        count_x = (20 + self._num_sub_steps * dot_gap + dot_r * 2 + 6) if self.long_test else 20
        count_surf = self.font_med.render(
            f"{sub_count} peak{'s' if sub_count != 1 else ''} detected", True, ACCENT_COLOR
        )
        self.screen.blit(count_surf, (count_x, dot_y - 8))

        # Peak vector arrow (right half of top zone)
        if self._last_peak is not None:
            self._draw_peak_arrow(w // 2, top_h, self._last_peak)

        # Advance prompt
        if sub_count >= 1:
            ready_surf = self.font_med.render("[Enter] Next", True, BAR_POS_COLOR)
            self.screen.blit(ready_surf, (20, 134))
        else:
            waiting_surf = self.font_small.render("(waiting for first peak...)", True, DIM_COLOR)
            self.screen.blit(waiting_surf, (20, 134))

        self._draw_hint("[R] Retry  [Backspace] Back", top_h)

    # --- RESULTS ---

    def _render_results(self, top_h: int) -> None:
        self._draw_title("Calibration Results")

        if self.results is None:
            computing = self.font_med.render("Computing...", True, DIM_COLOR)
            self.screen.blit(computing, (20, 60))
            return

        if "error" in self.results:
            err = self.font_med.render(f"Error: {self.results['error']}", True, BAR_NEG_COLOR)
            self.screen.blit(err, (20, 60))
            self._draw_hint("[Q] Quit", top_h)
            return

        y = 50
        line_h = 22

        def draw_line(text: str, color=TEXT_COLOR, size: int = 18) -> None:
            nonlocal y
            font = pygame.font.SysFont("monospace", size)
            surf = font.render(text, True, color)
            self.screen.blit(surf, (20, y))
            y += line_h

        draw_line(f"Sensor Type: {self.sensor_type}", TEXT_COLOR, 18)
        y += 4

        # X sensor
        draw_line("Nudge X Sensor:", ACCENT_COLOR, 20)
        draw_line(f"  Dead Zone:  {self.results.get('dead_zone_x', 0.0) * 100:.1f}%")
        draw_line(f"  Gain:       {self.results.get('gain_x', 0.0) * 100:.1f}%")
        draw_line(f"  Limit:      {self.results.get('limit_x', 0.0):.2f}")
        draw_line(f"  Reversed:   {'Yes' if self.results.get('reversed_x', False) else 'No'}")

        y += 4

        # Y sensor
        draw_line("Nudge Y Sensor:", ACCENT_COLOR, 20)
        draw_line(f"  Dead Zone:  {self.results.get('dead_zone_y', 0.0) * 100:.1f}%")
        draw_line(f"  Gain:       {self.results.get('gain_y', 0.0) * 100:.1f}%")
        draw_line(f"  Limit:      {self.results.get('limit_y', 0.0):.2f}")
        draw_line(f"  Reversed:   {'Yes' if self.results.get('reversed_y', False) else 'No'}")

        y += 4

        warnings = self.results.get("warnings", [])
        for w in warnings:
            draw_line(f"  WARNING: {w}", PEAK_COLOR, 16)

        self._draw_hint("[C] Copy  [S] Save  [Q] Quit", top_h)

    # -----------------------------------------------------------------------
    # Bottom zone: sensor visualization
    # -----------------------------------------------------------------------

    def _render_bottom_zone(self, bot_y: int, bot_h: int) -> None:
        w = self.screen.get_width()
        margin = 10
        bar_section_h = min(110, bot_h // 2)

        axes_info = [
            (self.x_axis, "X", TEXT_COLOR, self._peak_hold_x),
            (self.y_axis, "Y", TEXT_COLOR, self._peak_hold_y),
            (self.z_axis, "Z", DIM_COLOR, self._peak_hold_z),
        ]
        bar_h = 18
        bar_w = int((w - 200) * 0.50)

        for i, (ax_name, label, color, peak_hold) in enumerate(axes_info):
            by = bot_y + margin + i * (bar_h + 8)
            val = self._read_axis(ax_name) if ax_name else 0.0

            lbl_surf = self.font_small.render(f"{label}:", True, color)
            self.screen.blit(lbl_surf, (margin, by + 2))

            self._draw_axis_bar(60, by, bar_w, bar_h, val, dim=(color == DIM_COLOR))

            val_surf = self.font_small.render(f"{val:+.3f}", True, color)
            self.screen.blit(val_surf, (60 + bar_w + 8, by + 2))

            # Peak hold value
            peak_x = 60 + bar_w + 80
            peak_surf = self.font_small.render(f"pk:{peak_hold:.3f}", True, PEAK_COLOR)
            self.screen.blit(peak_surf, (peak_x, by + 2))


        wave_y = bot_y + bar_section_h + 4
        wave_h = bot_h - bar_section_h - margin * 2
        wave_w = w - margin * 2
        if wave_h > 20:
            self._render_waveform(margin, wave_y, wave_w, wave_h)

    def _draw_axis_bar(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        value: float,
        dim: bool = False,
    ) -> None:
        cx = x + w // 2

        pygame.draw.rect(self.screen, (50, 50, 60), pygame.Rect(x, y, w, h), border_radius=3)

        clamped = max(-1.0, min(1.0, value))
        fill_w = int(abs(clamped) * (w // 2))
        if fill_w > 0:
            if clamped >= 0:
                fill_rect = pygame.Rect(cx, y + 1, fill_w, h - 2)
                color = BAR_POS_COLOR if not dim else (40, 100, 50)
            else:
                fill_rect = pygame.Rect(cx - fill_w, y + 1, fill_w, h - 2)
                color = BAR_NEG_COLOR if not dim else (100, 40, 40)
            pygame.draw.rect(self.screen, color, fill_rect, border_radius=2)

        pygame.draw.line(self.screen, DIM_COLOR, (cx, y), (cx, y + h - 1))
        pygame.draw.rect(self.screen, DIM_COLOR, pygame.Rect(x, y, w, h), 1, border_radius=3)

    def _render_waveform(self, x: int, y: int, w: int, h: int) -> None:
        pygame.draw.rect(self.screen, (25, 25, 35), pygame.Rect(x, y, w, h))
        pygame.draw.rect(self.screen, DIM_COLOR, pygame.Rect(x, y, w, h), 1)

        mid_y = y + h // 2
        pygame.draw.line(self.screen, (60, 60, 70), (x, mid_y), (x + w, mid_y))

        samples = list(self.waveform)
        if len(samples) < 2:
            return

        def to_screen(idx: int, val: float) -> tuple[int, int]:
            sx = x + int(idx / (len(samples) - 1) * (w - 1))
            sy = mid_y - int(val * (h // 2 - 2))
            return sx, sy

        x_pts = [to_screen(i, clamp(s[1])) for i, s in enumerate(samples)]
        if len(x_pts) >= 2:
            pygame.draw.lines(self.screen, (80, 140, 220), False, x_pts, 1)

        y_pts = [to_screen(i, clamp(s[2])) for i, s in enumerate(samples)]
        if len(y_pts) >= 2:
            pygame.draw.lines(self.screen, (80, 200, 100), False, y_pts, 1)

        if samples:
            t_start = samples[0][0]
            t_end = samples[-1][0]
            t_range = t_end - t_start
            if t_range > 0:
                for peak in self.detected_peaks:
                    pt = peak.timestamp_ms / 1000.0
                    if pt < t_start or pt > t_end:
                        continue
                    norm = (pt - t_start) / t_range
                    px = x + int(norm * (w - 1))
                    py_x = mid_y - int(clamp(peak.peak_ax) * (h // 2 - 2))
                    py_y = mid_y - int(clamp(peak.peak_ay) * (h // 2 - 2))
                    pygame.draw.circle(self.screen, PEAK_COLOR, (px, py_x), 4)
                    pygame.draw.circle(self.screen, PEAK_COLOR, (px, py_y), 4)

        lx = x + 4
        ly = y + 3
        pygame.draw.line(self.screen, (80, 140, 220), (lx, ly + 5), (lx + 14, ly + 5), 2)
        self.screen.blit(self.font_small.render("X", True, (80, 140, 220)), (lx + 16, ly))
        pygame.draw.line(self.screen, (80, 200, 100), (lx + 30, ly + 5), (lx + 44, ly + 5), 2)
        self.screen.blit(self.font_small.render("Y", True, (80, 200, 100)), (lx + 46, ly))

    # -----------------------------------------------------------------------
    # Clipboard and save
    # -----------------------------------------------------------------------

    def _format_results_text(self) -> str:
        if not self.results:
            return "No results available."
        r = self.results
        lines = ["VPX Nudge Calibration Results", "=" * 34, ""]
        lines.append(f"Sensor Type: {self.sensor_type}")
        lines.append("")
        lines += [
            "Nudge X Sensor:",
            f"  Dead Zone:  {r.get('dead_zone_x', 0.0) * 100:.1f}%",
            f"  Gain:       {r.get('gain_x', 0.0) * 100:.1f}%",
            f"  Limit:      {r.get('limit_x', 0.0):.2f}",
            f"  Reversed:   {'Yes' if r.get('reversed_x', False) else 'No'}",
            "",
        ]
        lines += [
            "Nudge Y Sensor:",
            f"  Dead Zone:  {r.get('dead_zone_y', 0.0) * 100:.1f}%",
            f"  Gain:       {r.get('gain_y', 0.0) * 100:.1f}%",
            f"  Limit:      {r.get('limit_y', 0.0):.2f}",
            f"  Reversed:   {'Yes' if r.get('reversed_y', False) else 'No'}",
            "",
        ]
        warnings = self.results.get("warnings", [])
        if warnings:
            lines.append("")
            for w in warnings:
                lines.append(f"WARNING: {w}")

        # Debug section
        debug_lines = self.results.get("debug_lines", [])
        if debug_lines:
            lines.append("")
            lines.append("=" * 34)
            lines.append("Debug Log")
            lines.append("=" * 34)
            lines.append(f"Device: {self.selected_device.name if self.selected_device else 'N/A'}")
            lines.append(f"X Axis: {self.x_axis}")
            lines.append(f"Y Axis: {self.y_axis}")
            lines.append(f"Z Axis: {self.z_axis or 'N/A'}")
            lines.append("")
            for dl in debug_lines:
                lines.append(dl)

        return "\n".join(lines)

    def _copy_results(self) -> None:
        text = self._format_results_text()
        system = platform.system()
        try:
            if system == "Darwin":
                subprocess.run(["pbcopy"], input=text.encode(), check=True)
            elif system == "Linux":
                subprocess.run(["xclip", "-selection", "clipboard"], input=text.encode(), check=True)
            elif system == "Windows":
                subprocess.run(["clip"], input=text.encode(), check=True)
            self._status_msg = "Results copied to clipboard."
        except Exception as exc:
            self._status_msg = f"Copy failed: {exc}"

    def _save_results(self) -> None:
        text = self._format_results_text()
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
        os.makedirs(results_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(results_dir, f"nudge_calibration_{timestamp}.txt")
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            self._status_msg = f"Saved to {path}"
            print(f"[cal] Results saved to {path}")
        except Exception as exc:
            self._status_msg = f"Save failed: {exc}"

    # -----------------------------------------------------------------------
    # Drawing helpers
    # -----------------------------------------------------------------------

    def _draw_peak_arrow(self, zone_x: int, zone_h: int, peak: Peak) -> None:
        """Draw a vector arrow for peak in the region to the right of zone_x."""
        import math as _math
        w = self.screen.get_width()
        zone_w = w - zone_x
        cx = zone_x + zone_w // 2
        cy = zone_h // 2

        # Sensor convention: left nudge → -X. Flip X so arrow shows cabinet movement
        # direction (left nudge → arrow points right). Y was already correct.
        dx = -peak.peak_ax
        dy = -peak.peak_ay
        mag = _math.hypot(dx, dy)

        # Draw crosshair reference
        pygame.draw.line(self.screen, (60, 70, 60), (zone_x, cy), (w, cy), 1)
        pygame.draw.line(self.screen, (60, 70, 60), (cx, 16), (cx, zone_h - 16), 1)

        # Axis labels
        self.screen.blit(self.font_small.render("+X", True, DIM_COLOR), (w - 26, cy - 16))
        self.screen.blit(self.font_small.render("+Y", True, DIM_COLOR), (cx + 4, 16))

        if mag < 0.001:
            return

        max_radius = min(zone_w, zone_h) // 2 - 20
        scale = max_radius  # magnitude 1.0 = max_radius px; can exceed for >1.0

        ex = int(cx + dx * scale)
        ey = int(cy + dy * scale)

        # Clamp endpoint for display but keep arrowhead at true scaled position
        arrow_color = PEAK_COLOR

        pygame.draw.line(self.screen, arrow_color, (cx, cy), (ex, ey), 3)

        # Arrowhead
        angle = _math.atan2(ey - cy, ex - cx)
        head_len = 14
        head_angle = 0.45  # radians
        for side in (head_angle, -head_angle):
            hx = int(ex - head_len * _math.cos(angle - side))
            hy = int(ey - head_len * _math.sin(angle - side))
            pygame.draw.line(self.screen, arrow_color, (ex, ey), (hx, hy), 3)

        # Magnitude label near tip
        mag_text = f"{mag:.3f}"
        mag_surf = self.font_small.render(mag_text, True, arrow_color)
        label_x = ex + 8 if ex < cx + max_radius - 40 else ex - mag_surf.get_width() - 8
        label_y = ey - mag_surf.get_height() - 4
        self.screen.blit(mag_surf, (label_x, label_y))

    def _draw_title(self, text: str) -> None:
        surf = self.font_large.render(text, True, ACCENT_COLOR)
        self.screen.blit(surf, (10, 8))

    def _draw_hint(self, text: str, top_h: int) -> None:
        surf = self.font_small.render(text, True, DIM_COLOR)
        self.screen.blit(surf, (10, top_h - surf.get_height() - 6))


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="VPX Nudge Calibration Tool")
    parser.add_argument(
        "--target", type=float, default=3.0,
        help="Target output value that an average nudge maps to (default: 3.0)",
    )
    parser.add_argument(
        "--longtest", action="store_true",
        help="Include gentle and sharp nudge sub-steps in addition to average",
    )
    args = parser.parse_args()

    pygame.init()
    app = CalibrationApp(target_output=args.target, long_test=args.longtest)
    app.run()
    pygame.quit()
    sys.exit(0)
