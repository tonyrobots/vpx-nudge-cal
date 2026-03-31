# VPX Nudge Calibration Tool

A standalone calibration tool for [Visual Pinball](https://github.com/vpinball/vpinball) nudge sensors. Guides you through standard pinball actions, measures your sensor's response, and computes the correct VPX gain/limit/dead zone settings.

## Supported Devices

- **SDL joysticks** (XInput, DirectInput, USB accelerometers)
- **Open Pinball Device** (Pinscape, etc. via HID)

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python nudge_cal.py
```

## Calibration Sequence

1. **Select device** — choose your input device
2. **Select sensor type** — Acceleration or Velocity
3. **Select axes** — confirm or reassign X/Y axes (always prompted for 3+ axis SDL devices)
4. **Rest** — measures noise floor for dead zone
5. **Nudge forward** — gentle, medium, sharp (Y-axis calibration + orientation)
6. **Nudge left** — gentle, medium, sharp (X-axis calibration + polarity)
7. **Nudge right** — gentle, medium, sharp (confirm X polarity)

## Output

Results are saved to `results/nudge_calibration_YYYYMMDD_HHMMSS.txt` with a debug log section.

The tool computes settings for VPX's in-game Sensor Setup page:

- Dead Zone (per axis)
- Gain (per axis)
- Limit (per axis)
- Axis inversion (per axis)
- Sensor orientation angle

## Debug Logging

Console output is tagged `[cal]` and `[devices]`, showing:
- Device enumeration and HID detection
- Noise floor, threshold, and axis selection
- Every peak lifecycle (tracking, updates, sign-lock rejections, blanking)
- Full calibration computation breakdown

The saved results file includes a Debug Log section with all peak data and intermediate calibration values.

## Keys

| Key | Action |
|-----|--------|
| Enter/Space | Advance to next step |
| Backspace | Go back one step |
| R | Retry current step |
| C | Copy results to clipboard |
| S | Save results to file |
| Q/Esc | Quit |
