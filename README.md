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

1. **Select device** and axes
2. **Rest** — measures noise floor for dead zone
3. **Nudge forward** — gentle, medium, sharp (Y-axis calibration + orientation)
4. **Nudge left** — gentle, medium, sharp (X-axis calibration + polarity)
5. **Nudge right** — gentle, medium, sharp (confirm X polarity)
6. **Slap save x3** — quick left-right hit pairs (max output calibration)

## Output

The tool computes and displays settings to enter into VPX's in-game Sensor Setup page:

- Dead Zone (per axis)
- Gain (per axis)
- Limit (per axis)
- Axis inversion (per axis)
- Sensor orientation angle

## Keys

| Key | Action |
|-----|--------|
| Enter/Space | Advance to next step |
| Backspace | Go back one step |
| R | Retry current step |
| C | Copy results to clipboard |
| S | Save results to file |
| Q/Esc | Quit |
