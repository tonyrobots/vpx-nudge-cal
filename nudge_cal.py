"""
nudge_cal.py — VPX Nudge Calibration Tool

Main pygame application that guides the user through a nudge calibration
sequence, shows real-time sensor visualization, and computes VPX settings.
"""

import collections
import platform
import subprocess
import sys
import time
from enum import Enum, auto

import pygame

from devices import InputDevice, enumerate_devices
from peak_detect import (
    PeakDetector,
    SlapSaveDetector,
    Peak,
    SlapSavePair,
    compute_calibration,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
FPS = 60

BG_COLOR = (30, 30, 40)
TEXT_COLOR = (220, 220, 220)
ACCENT_COLOR = (100, 180, 255)
BAR_POS_COLOR = (80, 200, 100)
BAR_NEG_COLOR = (200, 80, 80)
PEAK_COLOR = (255, 220, 80)
DIM_COLOR = (120, 120, 130)

REST_DURATION_S = 3.0
TARGET_SLAP_OUTPUT = 1.0

# Layout split between top (instructions) and bottom (sensor viz) zones
TOP_ZONE_RATIO = 0.60


# ---------------------------------------------------------------------------
# CalibrationStep
# ---------------------------------------------------------------------------


class CalibrationStep(Enum):
    SELECT_DEVICE = auto()
    SELECT_AXES = auto()
    REST = auto()
    NUDGE_FORWARD = auto()
    NUDGE_LEFT = auto()
    NUDGE_RIGHT = auto()
    SLAP_SAVE = auto()
    RESULTS = auto()


# Step ordering used for advance/go-back navigation
STEP_ORDER = [
    CalibrationStep.SELECT_DEVICE,
    CalibrationStep.SELECT_AXES,
    CalibrationStep.REST,
    CalibrationStep.NUDGE_FORWARD,
    CalibrationStep.NUDGE_LEFT,
    CalibrationStep.NUDGE_RIGHT,
    CalibrationStep.SLAP_SAVE,
    CalibrationStep.RESULTS,
]


# ---------------------------------------------------------------------------
# CalibrationApp
# ---------------------------------------------------------------------------


class CalibrationApp:
    def __init__(self):
        # --- display ---
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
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

        # --- axis selection ---
        self.x_axis: str | None = None
        self.y_axis: str | None = None
        self.z_axis: str | None = None
        # Which axis slot is being selected (0 = X, 1 = Y)
        self._axis_pick_slot: int = 0

        # --- waveform history: deque of (timestamp, ax, ay, az) ---
        # 3 seconds of history at 60 fps = 180 samples
        self.waveform: collections.deque = collections.deque(maxlen=180)

        # --- detected peaks for waveform overlay ---
        self.detected_peaks: list[Peak] = []

        # --- calibration data ---
        self.noise_samples: list[tuple[float, float]] = []
        self.forward_peaks: list[Peak] = []
        self.left_peaks: list[Peak] = []
        self.right_peaks: list[Peak] = []
        self.slap_pairs: list[SlapSavePair] = []
        self.results: dict | None = None

        # --- sub-step: 0=gentle, 1=medium, 2=sharp ---
        self.sub_step: int = 0

        # --- REST timing ---
        self._rest_start: float = 0.0

        # --- peak flash feedback ---
        self._peak_flash_timer: float = 0.0  # seconds remaining
        PEAK_FLASH_DURATION = 0.4
        self._peak_flash_duration = PEAK_FLASH_DURATION

        # --- detectors (created when axes are known) ---
        self._peak_detector: PeakDetector | None = None
        self._slap_detector: SlapSaveDetector | None = None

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

        elif self.step == CalibrationStep.SELECT_AXES:
            self._keydown_select_axes(key)

        elif self.step == CalibrationStep.RESULTS:
            self._keydown_results(key)

        elif self.step in (
            CalibrationStep.NUDGE_FORWARD,
            CalibrationStep.NUDGE_LEFT,
            CalibrationStep.NUDGE_RIGHT,
            CalibrationStep.SLAP_SAVE,
        ):
            # Space/Enter manually advance (useful for testing without sensor)
            if key in (pygame.K_SPACE, pygame.K_RETURN):
                self.advance_step()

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

    def _keydown_select_axes(self, key: int) -> None:
        if self.selected_device is None:
            return
        axis_names = list(self.selected_device.get_axes().keys())
        if pygame.K_1 <= key <= pygame.K_9:
            idx = key - pygame.K_1
            if idx < len(axis_names):
                self._pick_axis(axis_names[idx])

    def _keydown_results(self, key: int) -> None:
        if key == pygame.K_c:
            self._copy_results()
        elif key == pygame.K_s:
            self._save_results()
        elif key == pygame.K_q:
            self.running = False

    def _handle_mouse(self, event: pygame.event.Event) -> None:
        mx, my = event.pos

        if self.step == CalibrationStep.SELECT_DEVICE:
            # Click on device row
            for i, _dev in enumerate(self.devices):
                row_y = 80 + i * 36
                rect = pygame.Rect(20, row_y, WINDOW_WIDTH - 40, 32)
                if rect.collidepoint(mx, my):
                    self._select_device_at(i)
                    return

        elif self.step == CalibrationStep.SELECT_AXES:
            if self.selected_device is None:
                return
            axis_names = list(self.selected_device.get_axes().keys())
            for i, name in enumerate(axis_names):
                row_y = 80 + i * 36
                rect = pygame.Rect(20, row_y, WINDOW_WIDTH - 40, 32)
                if rect.collidepoint(mx, my):
                    self._pick_axis(name)
                    return

    # -----------------------------------------------------------------------
    # Axis picking helpers
    # -----------------------------------------------------------------------

    def _pick_axis(self, axis_name: str) -> None:
        """Assign the named axis to the current pick slot (X then Y)."""
        if self._axis_pick_slot == 0:
            self.x_axis = axis_name
            self._axis_pick_slot = 1
        elif self._axis_pick_slot == 1:
            # Reject if same as X
            if axis_name == self.x_axis:
                self._status_msg = "Y axis must differ from X axis"
                return
            self.y_axis = axis_name
            # Auto-select Z: first axis that is neither X nor Y
            if self.selected_device:
                for name in self.selected_device.get_axes():
                    if name not in (self.x_axis, self.y_axis):
                        self.z_axis = name
                        break
            self.advance_step()

    # -----------------------------------------------------------------------
    # Device selection
    # -----------------------------------------------------------------------

    def _select_device_at(self, idx: int) -> None:
        if not self.devices:
            return
        idx = max(0, min(idx, len(self.devices) - 1))
        self.device_cursor = idx
        self.selected_device = self.devices[idx]
        # Auto-select axes for OpenPinDev or 2-axis devices
        axis_names = list(self.selected_device.get_axes().keys())
        from devices import OpenPinDevDevice
        if isinstance(self.selected_device, OpenPinDevDevice) and "Accel X" in axis_names and "Accel Y" in axis_names:
            self.x_axis = "Accel X"
            self.y_axis = "Accel Y"
            self.advance_step()
            self.advance_step()  # skip SELECT_AXES
            return

        if len(axis_names) == 2:
            self.x_axis = axis_names[0]
            self.y_axis = axis_names[1]
            self.z_axis = None
            self.advance_step()
            self.advance_step()  # skip SELECT_AXES
            return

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
        elif self.step == CalibrationStep.SLAP_SAVE:
            self._update_slap()
        elif self.step == CalibrationStep.RESULTS:
            self._update_results()

    def _append_waveform(self) -> None:
        """Read current axis values and push a sample onto the waveform deque."""
        if self.selected_device is None:
            return
        ax = self._read_axis(self.x_axis)
        ay = self._read_axis(self.y_axis)
        az = self._read_axis(self.z_axis)
        self.waveform.append((time.monotonic(), ax, ay, az))

    def _read_axis(self, axis_name: str | None) -> float:
        """Return the current value of a named axis, or 0.0 if unavailable."""
        if axis_name is None or self.selected_device is None:
            return 0.0
        return self.selected_device.get_axes().get(axis_name, 0.0)

    def _update_rest(self, dt: float) -> None:
        elapsed = time.monotonic() - self._rest_start
        ax = self._read_axis(self.x_axis)
        ay = self._read_axis(self.y_axis)
        self.noise_samples.append((ax, ay))

        if elapsed >= REST_DURATION_S:
            # Build peak detector with threshold = 3× peak noise level
            all_noise = [abs(v) for pair in self.noise_samples for v in pair]
            noise_peak = max(all_noise) if all_noise else 0.01
            threshold = max(noise_peak * 3, 0.01)
            self._peak_detector = PeakDetector(threshold=threshold)
            self._slap_detector = SlapSaveDetector(threshold=threshold)
            self.advance_step()

    def _update_nudge(self) -> None:
        if self._peak_detector is None:
            return
        ax = self._read_axis(self.x_axis)
        ay = self._read_axis(self.y_axis)
        peak = self._peak_detector.feed(int(time.monotonic() * 1000), ax, ay)
        if peak is not None:
            self._store_peak(peak)
            self._peak_flash_timer = self._peak_flash_duration
            self.sub_step += 1
            if self.sub_step >= 3:
                self.sub_step = 0
                self.advance_step()

    def _store_peak(self, peak: Peak) -> None:
        if self.step == CalibrationStep.NUDGE_FORWARD:
            self.forward_peaks.append(peak)
        elif self.step == CalibrationStep.NUDGE_LEFT:
            self.left_peaks.append(peak)
        elif self.step == CalibrationStep.NUDGE_RIGHT:
            self.right_peaks.append(peak)
        self.detected_peaks.append(peak)

    def _update_slap(self) -> None:
        if self._slap_detector is None:
            return
        ax = self._read_axis(self.x_axis)
        ay = self._read_axis(self.y_axis)
        pair = self._slap_detector.feed(int(time.monotonic() * 1000), ax, ay)
        if pair is not None:
            self.slap_pairs.append(pair)
            self._peak_flash_timer = self._peak_flash_duration
            if len(self.slap_pairs) >= 3:
                self.advance_step()

    def _update_results(self) -> None:
        if not self._results_computed:
            self._results_computed = True
            try:
                self.results = compute_calibration(
                    noise_samples=self.noise_samples,
                    forward_peaks=self.forward_peaks,
                    left_peaks=self.left_peaks,
                    right_peaks=self.right_peaks,
                    slap_pairs=self.slap_pairs,
                    target_slap_output=TARGET_SLAP_OUTPUT,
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
        """Called whenever we enter a new step."""
        if self.step == CalibrationStep.REST:
            self._rest_start = time.monotonic()
            self.noise_samples.clear()
        elif self.step == CalibrationStep.RESULTS:
            self._results_computed = False
            self.results = None

    def _clear_step_data(self, step: CalibrationStep) -> None:
        """Wipe accumulated data for a step so retry/back works cleanly."""
        if step == CalibrationStep.REST:
            self.noise_samples.clear()
            self._rest_start = time.monotonic()
        elif step == CalibrationStep.NUDGE_FORWARD:
            self.forward_peaks.clear()
            self.sub_step = 0
        elif step == CalibrationStep.NUDGE_LEFT:
            self.left_peaks.clear()
            self.sub_step = 0
        elif step == CalibrationStep.NUDGE_RIGHT:
            self.right_peaks.clear()
            self.sub_step = 0
        elif step == CalibrationStep.SLAP_SAVE:
            self.slap_pairs.clear()
        elif step == CalibrationStep.RESULTS:
            self.results = None
            self._results_computed = False
        elif step == CalibrationStep.SELECT_AXES:
            self.x_axis = None
            self.y_axis = None
            self.z_axis = None
            self._axis_pick_slot = 0

    # -----------------------------------------------------------------------
    # Render
    # -----------------------------------------------------------------------

    def render(self) -> None:
        self.screen.fill(BG_COLOR)

        top_h = int(WINDOW_HEIGHT * TOP_ZONE_RATIO)
        bot_y = top_h
        bot_h = WINDOW_HEIGHT - top_h

        # Divider line between zones
        pygame.draw.line(self.screen, DIM_COLOR, (0, bot_y), (WINDOW_WIDTH, bot_y), 1)

        # Top zone: step-specific content
        top_clip = pygame.Rect(0, 0, WINDOW_WIDTH, top_h)
        self.screen.set_clip(top_clip)
        self._render_top_zone(top_h)
        self.screen.set_clip(None)

        # Bottom zone: sensor visualization
        bot_clip = pygame.Rect(0, bot_y, WINDOW_WIDTH, bot_h)
        self.screen.set_clip(bot_clip)
        self._render_bottom_zone(bot_y, bot_h)
        self.screen.set_clip(None)

        # Status message overlay (bottom of screen)
        if self._status_msg:
            surf = self.font_small.render(self._status_msg, True, PEAK_COLOR)
            self.screen.blit(surf, (10, WINDOW_HEIGHT - 20))

    # --- Top zone dispatch ---

    def _render_top_zone(self, top_h: int) -> None:
        dispatch = {
            CalibrationStep.SELECT_DEVICE: self._render_select_device,
            CalibrationStep.SELECT_AXES: self._render_select_axes,
            CalibrationStep.REST: self._render_rest,
            CalibrationStep.NUDGE_FORWARD: self._render_nudge,
            CalibrationStep.NUDGE_LEFT: self._render_nudge,
            CalibrationStep.NUDGE_RIGHT: self._render_nudge,
            CalibrationStep.SLAP_SAVE: self._render_slap_save,
            CalibrationStep.RESULTS: self._render_results,
        }
        fn = dispatch.get(self.step)
        if fn:
            fn(top_h)

    # --- SELECT_DEVICE ---

    def _render_select_device(self, top_h: int) -> None:
        self._draw_title("Select Input Device")

        if not self.devices:
            msg = self.font_med.render("No devices found. Press [F5] to rescan.", True, PEAK_COLOR)
            self.screen.blit(msg, (20, 80))
        else:
            for i, dev in enumerate(self.devices):
                row_y = 80 + i * 36
                is_hover = i == self.device_cursor
                color = ACCENT_COLOR if is_hover else TEXT_COLOR
                bg_rect = pygame.Rect(18, row_y - 2, WINDOW_WIDTH - 36, 32)
                if is_hover:
                    pygame.draw.rect(self.screen, (50, 60, 80), bg_rect, border_radius=4)
                label = f"  {i + 1}. {dev.name}"
                surf = self.font_med.render(label, True, color)
                self.screen.blit(surf, (22, row_y + 4))

        hint = "[↑/↓] Navigate  [Enter] Select  [F5] Rescan  [ESC] Quit"
        self._draw_hint(hint, top_h)

    # --- SELECT_AXES ---

    def _render_select_axes(self, top_h: int) -> None:
        self._draw_title("Select Axes")

        if self.selected_device is None:
            return

        axis_names = list(self.selected_device.get_axes().keys())

        # Selection state header
        x_label = f"X axis: {self.x_axis} ✓" if self.x_axis else "X axis: (select below)"
        y_label = f"Y axis: {self.y_axis} ✓" if self.y_axis else "Y axis: (select below)"
        x_color = BAR_POS_COLOR if self.x_axis else DIM_COLOR
        y_color = BAR_POS_COLOR if self.y_axis else DIM_COLOR
        self.screen.blit(self.font_med.render(x_label, True, x_color), (20, 50))
        self.screen.blit(self.font_med.render(y_label, True, y_color), (300, 50))

        slot_name = "X" if self._axis_pick_slot == 0 else "Y"
        prompt = f"Click or press number to select {slot_name} axis:"
        self.screen.blit(self.font_small.render(prompt, True, ACCENT_COLOR), (20, 76))

        bar_w = 200
        for i, name in enumerate(axis_names):
            row_y = 96 + i * 36
            val = self.selected_device.get_axes().get(name, 0.0)

            # Highlight if already selected
            if name in (self.x_axis, self.y_axis):
                pygame.draw.rect(self.screen, (50, 70, 50), pygame.Rect(18, row_y - 2, WINDOW_WIDTH - 36, 32), border_radius=3)

            # Number label
            num_surf = self.font_med.render(f"{i + 1}. {name:<14}", True, TEXT_COLOR)
            self.screen.blit(num_surf, (22, row_y + 4))

            # Value bar
            bar_x = 220
            self._draw_axis_bar(bar_x, row_y + 8, bar_w, 16, val)

            # Numeric value
            val_surf = self.font_small.render(f"{val:+.3f}", True, TEXT_COLOR)
            self.screen.blit(val_surf, (bar_x + bar_w + 8, row_y + 6))

        self._draw_hint("[Click or 1-9] Pick axis  [Backspace] Back", top_h)

    # --- REST ---

    def _render_rest(self, top_h: int) -> None:
        self._draw_title("Measuring Noise Floor")

        msg = self.font_med.render("Keep hands off the table!", True, PEAK_COLOR)
        self.screen.blit(msg, (20, 60))

        elapsed = time.monotonic() - self._rest_start
        progress = min(elapsed / REST_DURATION_S, 1.0)

        # Countdown bar
        bar_x, bar_y, bar_w, bar_h = 40, 100, WINDOW_WIDTH - 80, 28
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
        step_titles = {
            CalibrationStep.NUDGE_FORWARD: "Nudge FORWARD",
            CalibrationStep.NUDGE_LEFT: "Nudge LEFT",
            CalibrationStep.NUDGE_RIGHT: "Nudge RIGHT",
        }
        title = step_titles.get(self.step, "Nudge")
        self._draw_title(title)

        # Flash overlay when a peak just arrived
        if self._peak_flash_timer > 0:
            alpha = int(180 * (self._peak_flash_timer / self._peak_flash_duration))
            flash_surf = pygame.Surface((WINDOW_WIDTH, int(WINDOW_HEIGHT * TOP_ZONE_RATIO)), pygame.SRCALPHA)
            flash_surf.fill((255, 220, 80, alpha))
            self.screen.blit(flash_surf, (0, 0))

        # Sub-step instruction with increasing visual weight
        sub_labels = ["Gently", "Medium", "Sharply!"]
        sub_sizes = [22, 26, 34]
        sub_colors = [DIM_COLOR, TEXT_COLOR, PEAK_COLOR]

        label_text = sub_labels[self.sub_step]
        font = pygame.font.SysFont("monospace", sub_sizes[self.sub_step], bold=(self.sub_step == 2))
        label_surf = font.render(label_text, True, sub_colors[self.sub_step])
        self.screen.blit(label_surf, (40, 68))

        # Progress dots
        dots_y = 120
        dot_r = 10
        dot_spacing = 36
        dots_x_start = 40
        peak_counts = {
            CalibrationStep.NUDGE_FORWARD: len(self.forward_peaks),
            CalibrationStep.NUDGE_LEFT: len(self.left_peaks),
            CalibrationStep.NUDGE_RIGHT: len(self.right_peaks),
        }
        completed = peak_counts.get(self.step, 0)
        for i in range(3):
            cx = dots_x_start + i * dot_spacing
            if i < completed:
                pygame.draw.circle(self.screen, PEAK_COLOR, (cx, dots_y), dot_r)
            else:
                pygame.draw.circle(self.screen, DIM_COLOR, (cx, dots_y), dot_r, 2)

        self._draw_hint("[R] Retry  [Backspace] Back", top_h)

    # --- SLAP_SAVE ---

    def _render_slap_save(self, top_h: int) -> None:
        self._draw_title("Slap Save")

        if self._peak_flash_timer > 0:
            alpha = int(180 * (self._peak_flash_timer / self._peak_flash_duration))
            flash_surf = pygame.Surface((WINDOW_WIDTH, int(WINDOW_HEIGHT * TOP_ZONE_RATIO)), pygame.SRCALPHA)
            flash_surf.fill((255, 220, 80, alpha))
            self.screen.blit(flash_surf, (0, 0))

        instr = self.font_med.render("Quick hit: LEFT then RIGHT", True, TEXT_COLOR)
        self.screen.blit(instr, (20, 62))

        count = len(self.slap_pairs)
        progress_text = f"{count} of 3"
        prog_surf = self.font_large.render(progress_text, True, ACCENT_COLOR)
        self.screen.blit(prog_surf, (20, 100))

        # Progress dots
        dot_r = 10
        dot_spacing = 36
        for i in range(3):
            cx = 40 + i * dot_spacing
            if i < count:
                pygame.draw.circle(self.screen, BAR_POS_COLOR, (cx, 148), dot_r)
            else:
                pygame.draw.circle(self.screen, DIM_COLOR, (cx, 148), dot_r, 2)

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

        # X sensor
        draw_line("Nudge X Sensor:", ACCENT_COLOR, 20)
        draw_line(f"  Dead Zone:  {self.results.get('dead_zone_x', 0.0) * 100:.1f}%")
        draw_line(f"  Gain:       {self.results.get('gain_x', 0.0) * 100:.1f}%")
        draw_line(f"  Limit:      {self.results.get('limit_x', 0.0):.2f}")
        draw_line(f"  Reversed:   {'Yes' if self.results.get('reversed_x', False) else 'No'}")

        y += 4  # small gap

        # Y sensor
        draw_line("Nudge Y Sensor:", ACCENT_COLOR, 20)
        draw_line(f"  Dead Zone:  {self.results.get('dead_zone_y', 0.0) * 100:.1f}%")
        draw_line(f"  Gain:       {self.results.get('gain_y', 0.0) * 100:.1f}%")
        draw_line(f"  Limit:      {self.results.get('limit_y', 0.0):.2f}")
        draw_line(f"  Reversed:   {'Yes' if self.results.get('reversed_y', False) else 'No'}")

        y += 4

        orientation = self.results.get("orientation_deg", 0.0)
        draw_line(f"Orientation: {orientation:.1f}\u00b0", TEXT_COLOR, 20)

        # Warnings
        warnings = self.results.get("warnings", [])
        for w in warnings:
            draw_line(f"  WARNING: {w}", PEAK_COLOR, 16)

        self._draw_hint("[C] Copy  [S] Save  [Q] Quit", top_h)

    # -----------------------------------------------------------------------
    # Bottom zone: sensor visualization
    # -----------------------------------------------------------------------

    def _render_bottom_zone(self, bot_y: int, bot_h: int) -> None:
        margin = 10
        bar_section_h = min(90, bot_h // 2)

        # Three axis bars
        axes_info = [
            (self.x_axis, "X", TEXT_COLOR),
            (self.y_axis, "Y", TEXT_COLOR),
            (self.z_axis, "Z", DIM_COLOR),
        ]
        bar_h = 18
        bar_w = int((WINDOW_WIDTH - 120) * 0.55)
        bar_cx = 60 + bar_w // 2  # center x of bar area

        for i, (ax_name, label, color) in enumerate(axes_info):
            by = bot_y + margin + i * (bar_h + 8)
            val = self._read_axis(ax_name) if ax_name else 0.0

            # Label
            lbl_surf = self.font_small.render(f"{label}:", True, color)
            self.screen.blit(lbl_surf, (margin, by + 2))

            # Bar
            self._draw_axis_bar(60, by, bar_w, bar_h, val, dim=(color == DIM_COLOR))

            # Value
            val_surf = self.font_small.render(f"{val:+.3f}", True, color)
            self.screen.blit(val_surf, (60 + bar_w + 8, by + 2))

        # Waveform plot below bars
        wave_y = bot_y + bar_section_h + 4
        wave_h = bot_h - bar_section_h - margin * 2
        wave_w = WINDOW_WIDTH - margin * 2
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
        """Draw a zero-centered horizontal bar for a single axis value."""
        cx = x + w // 2

        # Background track
        pygame.draw.rect(self.screen, (50, 50, 60), pygame.Rect(x, y, w, h), border_radius=3)

        # Filled portion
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

        # Center tick
        pygame.draw.line(self.screen, DIM_COLOR, (cx, y), (cx, y + h - 1))

        # Border
        pygame.draw.rect(self.screen, DIM_COLOR, pygame.Rect(x, y, w, h), 1, border_radius=3)

    def _render_waveform(self, x: int, y: int, w: int, h: int) -> None:
        """Render scrolling X/Y waveform plot."""
        # Background
        pygame.draw.rect(self.screen, (25, 25, 35), pygame.Rect(x, y, w, h))
        pygame.draw.rect(self.screen, DIM_COLOR, pygame.Rect(x, y, w, h), 1)

        # Zero line
        mid_y = y + h // 2
        pygame.draw.line(self.screen, (60, 60, 70), (x, mid_y), (x + w, mid_y))

        samples = list(self.waveform)
        if len(samples) < 2:
            return

        def to_screen(idx: int, val: float) -> tuple[int, int]:
            sx = x + int(idx / (len(samples) - 1) * (w - 1))
            sy = mid_y - int(val * (h // 2 - 2))
            return sx, sy

        # X axis waveform (blue)
        x_pts = [to_screen(i, clamp(s[1])) for i, s in enumerate(samples)]
        if len(x_pts) >= 2:
            pygame.draw.lines(self.screen, (80, 140, 220), False, x_pts, 1)

        # Y axis waveform (green)
        y_pts = [to_screen(i, clamp(s[2])) for i, s in enumerate(samples)]
        if len(y_pts) >= 2:
            pygame.draw.lines(self.screen, (80, 200, 100), False, y_pts, 1)

        # Detected peaks as yellow dots
        if samples:
            t_start = samples[0][0]
            t_end = samples[-1][0]
            t_range = t_end - t_start
            if t_range > 0:
                for peak in self.detected_peaks:
                    # Convert peak timestamp (ms) to seconds for comparison with waveform
                    pt = peak.timestamp_ms / 1000.0
                    if pt < t_start or pt > t_end:
                        continue
                    norm = (pt - t_start) / t_range
                    px = x + int(norm * (w - 1))
                    pv_x = peak.peak_ax
                    pv_y = peak.peak_ay
                    py_x = mid_y - int(clamp(pv_x) * (h // 2 - 2))
                    py_y = mid_y - int(clamp(pv_y) * (h // 2 - 2))
                    pygame.draw.circle(self.screen, PEAK_COLOR, (px, py_x), 4)
                    pygame.draw.circle(self.screen, PEAK_COLOR, (px, py_y), 4)

        # Legend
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
        lines.append(f"Orientation: {self.results.get('orientation_deg', 0.0):.1f}\u00b0")
        warnings = self.results.get("warnings", [])
        if warnings:
            lines.append("")
            for w in warnings:
                lines.append(f"WARNING: {w}")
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
        path = "nudge_calibration_results.txt"
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            self._status_msg = f"Saved to {path}"
        except Exception as exc:
            self._status_msg = f"Save failed: {exc}"

    # -----------------------------------------------------------------------
    # Drawing helpers
    # -----------------------------------------------------------------------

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
    """Clamp value to [lo, hi]."""
    return max(lo, min(hi, v))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    pygame.init()
    app = CalibrationApp()
    app.run()
    pygame.quit()
    sys.exit(0)
