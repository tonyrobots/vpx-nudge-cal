"""
devices.py - Device abstraction module for the VPX Nudge Calibration Tool.

Provides a unified interface over two input backends:
  - SDLDevice: wraps pygame.joystick.Joystick (XInput, DirectInput, USB accelerometers)
  - OpenPinDevDevice: reads OpenPinballDevice HID reports directly via hidapi

Prerequisites:
  - pygame must be initialized (pygame.init() or pygame.joystick.init()) before
    constructing any SDLDevice or calling enumerate_devices().
  - hidapi (the 'hid' package) is an optional dependency; OpenPinDev support is
    silently skipped when it is not installed.
"""

import struct
from abc import ABC, abstractmethod

import pygame
import pygame.joystick

# hidapi is optional — OpenPinDev support degrades gracefully without it.
try:
    import hid as hidapi
    _HID_AVAILABLE = True
except ImportError:
    _HID_AVAILABLE = False


class InputDevice(ABC):
    """Unified interface for all input device backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def get_axes(self) -> dict[str, float]:
        """Return a mapping of axis names to values normalized to [-1.0, 1.0]."""
        ...

    @abstractmethod
    def update(self) -> None:
        """Poll for new data from the device."""
        ...

    @abstractmethod
    def close(self) -> None:
        ...

    @abstractmethod
    def get_num_axes(self) -> int:
        ...


class SDLDevice(InputDevice):
    """
    Wraps a pygame.joystick.Joystick.

    Covers XInput controllers, DirectInput devices, and most USB accelerometers
    that enumerate as HID joysticks. pygame already normalizes axis values to
    [-1.0, 1.0].
    """

    def __init__(self, joystick_index: int) -> None:
        self._joystick = pygame.joystick.Joystick(joystick_index)
        self._joystick.init()

    @property
    def name(self) -> str:
        return self._joystick.get_name()

    def get_axes(self) -> dict[str, float]:
        return {
            f"Axis {i}": self._joystick.get_axis(i)
            for i in range(self._joystick.get_numaxes())
        }

    def update(self) -> None:
        pass  # pygame event pump handles state updates centrally

    def close(self) -> None:
        self._joystick.quit()

    def get_num_axes(self) -> int:
        return self._joystick.get_numaxes()


# HID usage page / usage that identifies an OpenPinballDevice
_OPD_USAGE_PAGE = 0x05  # Game Controls
_OPD_USAGE      = 0x02  # Pinball Device

# Struct format for the OPD v1 input report (little-endian, packed):
#   uint64  timestamp
#   uint32  genericButtons
#   uint32  pinballButtons
#   int16   axNudge, ayNudge, vxNudge, vyNudge, plungerPos, plungerSpeed
_OPD_REPORT_FMT   = '<QII6h'
_OPD_REPORT_SIZE  = struct.calcsize(_OPD_REPORT_FMT)  # 28 bytes

_INT16_NORM = 32768.0


class OpenPinDevDevice(InputDevice):
    """
    Reads OpenPinballDevice HID reports directly via hidapi.

    Discovery matches VPX's OpenPinDevHandler.cpp logic:
      usage_page == 0x05 (Game Controls) AND usage == 0x02 (Pinball Device).

    Full OPD verification would additionally check for the
    "OpenPinballDeviceStruct/" signature in the report descriptor string.
    """

    def __init__(self, hid_device_info: dict) -> None:
        self._name: str = hid_device_info.get("product_string") or "OpenPinballDevice"
        path: bytes = hid_device_info["path"]

        self._device = hidapi.Device()
        self._device.open_path(path)
        self._device.set_nonblocking(True)

        self._ax: float = 0.0
        self._ay: float = 0.0
        self._vx: float = 0.0
        self._vy: float = 0.0

    @property
    def name(self) -> str:
        return self._name

    def get_axes(self) -> dict[str, float]:
        return {
            "Accel X": self._ax,
            "Accel Y": self._ay,
            "Vel X":   self._vx,
            "Vel Y":   self._vy,
        }

    def update(self) -> None:
        """Drain the HID buffer so get_axes() reflects the latest report."""
        while True:
            data = self._device.read(64)
            if not data:
                break

            # First byte is HID report ID; skip it
            payload = bytes(data[1:])
            if len(payload) < _OPD_REPORT_SIZE:
                continue

            (
                _timestamp,
                _generic_buttons,
                _pinball_buttons,
                ax_raw, ay_raw, vx_raw, vy_raw,
                _plunger_pos, _plunger_speed,
            ) = struct.unpack_from(_OPD_REPORT_FMT, payload)

            self._ax = ax_raw / _INT16_NORM
            self._ay = ay_raw / _INT16_NORM
            self._vx = vx_raw / _INT16_NORM
            self._vy = vy_raw / _INT16_NORM

    def close(self) -> None:
        self._device.close()

    def get_num_axes(self) -> int:
        return 4


def enumerate_devices() -> list[InputDevice]:
    """Discover all available input devices (SDL joysticks + OpenPinDev HID)."""
    devices: list[InputDevice] = []

    if not pygame.joystick.get_init():
        pygame.joystick.init()

    for i in range(pygame.joystick.get_count()):
        devices.append(SDLDevice(i))

    print(f"[devices] hidapi available: {_HID_AVAILABLE}")

    if _HID_AVAILABLE:
        try:
            all_hid = list(hidapi.enumerate(0, 0))
            print(f"[devices] HID devices enumerated: {len(all_hid)}")
            for info in all_hid:
                up = info.get("usage_page")
                u = info.get("usage")
                print(f"[devices]   usage_page=0x{up:04X} usage=0x{u:04X} name={info.get('product_string', '')!r}")
                if up == _OPD_USAGE_PAGE and u == _OPD_USAGE:
                    try:
                        devices.append(OpenPinDevDevice(info))
                    except OSError as exc:
                        print(f"[devices]   OPD device found but failed to open: {exc}")
        except Exception as exc:
            print(f"[devices] HID enumeration error: {exc}")

    return devices
