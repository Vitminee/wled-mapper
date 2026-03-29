# WLED Mapper

This project lets you capture LED positions from a camera, adjust the layout, and export both the LED map and a 2D gap mask.

![showcase](https://github.com/user-attachments/assets/01fee45c-910b-40fe-9166-78a9f6adf9c2)

(randomly dropped lights on the floor)

---

## ✨ New Features

* **Completely redesigned UI**
* **Smooth live webcam feed** (also visible during scanning)
* **Webcam mask overlay** to visualize brightness threshold detection
* **Automatic brightness calibration** (sets a usable default automatically)
* **Improved camera handling**

  * Prevents crashes if the camera is already in use
* **Manual LED placement**

  * Click directly on the camera image if detection fails
* **Live parameter updates**

  * Adjust settings while mapping is running
* **WLED recovery system**

  * Automatically pauses if the connection is lost
  * Resume mapping without restarting

---

## Prerequisites

* Python 3.10+
* Camera accessible to the host machine
* WLED controller reachable via HTTP on your network

---

## Setup

```bash
python -m venv .venv
.venv\\Scripts\\activate  # on Windows
pip install -r requirements.txt
```

---

## Running the app

```bash
python server.py
```

Open `http://localhost:8000/` in your browser.

---

## UI Overview

The updated interface provides:

* **Device**

  * WLED host
  * LED count
  * Segment
  * Camera
* **Capture**

  * Frames per LED
  * Transition
  * Brightness threshold (auto + manual adjustment)
  * Skip-dim toggle
  * Prelight / Capture / Postlight delays
* **Live scan view**

  * Brightness mask overlay
  * Camera scatter plot
* **Manual interaction**

  * Click to place LEDs if detection fails
* **Live progress display**
* **Grid preview editor**
* **Download tools**

  * `ledmap.json`
  * `2d-gaps.json`

---

## Usage Guide

### 1) Prepare WLED

* Ensure the controller is reachable (open its UI, e.g., `http://10.0.0.50/`).
* Use a single segment covering the entire strip (start 0, length = LED count).
* Use a 1D LED layout in WLED (disable 2D matrix/panels).
* Disable any existing LED map in WLED.

---

### 2) Map LEDs

1. Open `http://localhost:8000/`.

2. Configure:

   * Host (e.g., `10.0.0.50`)
   * LEDs (strip length)
   * Segment (usually 0)
   * Camera
   * Frames per LED (2–8 recommended)
   * Transition (usually 0)
   * Click the "Auto" button next to the brightness slider. Make sure the mask in the preview is enabled and fully covers the image with the LEDs turned off.
   * Enable **Skip dim LEDs** if desired (not recommended, as you'll be prompted if detection fails)
   * Adjust timing (default is very fast— increase for more accuracy)

3. Click **Start Mapping**

#### During Mapping:

* Live webcam feed stays visible and smooth
* Brightness mask overlay shows detection threshold
* You can:

  * Adjust parameters live
  * Manually click LED positions or skip if detection fails for individual LEDs (only if Auto-Skip is disabled)
* If WLED disconnects:

  * Mapping pauses automatically
  * Fix the connection and resume without restarting

4. Mapping data is saved to:

```
data/mapping.csv
```

---

### 3) Shape the grid and export

* Adjust:

  * Step
  * Width
  * Height

Export options:

* **Generate ledmap.json**

  * WLED-compatible map (`map`, `width`, `height`)
* **Download 2D gaps**

  * `1/-1` grid mask

> Files are downloaded in the browser (not saved server-side)

---

## CLI usage (UNTESTED SINCE LAST UPDATE, MIGHT BE BROKEN)

Run mapping directly:

```bash
python scripts/map_leds.py http://wled.local 150 --camera-index 1 --output data/mapping.csv
```

Optional:

```bash
--skip-dim-leds
```

Convert to JSON:

```bash
python scripts/convert_mapping.py --step 15 --include-meta
```

---

## Troubleshooting

### ModuleNotFoundError: fastapi

```bash
pip install -r requirements.txt
```

### Camera not opened

* Verify camera index
* Close other apps using the camera

### WLED doesn’t light

* Verify host/IP is reachable
* Ensure correct segment setup
* Test manual `/win` calls
* Increase timing delays if needed

### WLED disconnects mid-scan

* Mapping pauses automatically
* Reconnect/reset WLED and validate connectivity by opening the WLED Web UI
* Resume mapping without losing progress

---

## Project structure

* Backend API: `server.py`
* Mapping logic: `scripts/map_leds.py`
* Conversion: `scripts/convert_mapping.py`
* Frontend UI: `ui/led_viewer.html`

---

## Contributing

Contributions are welcome!
Fork the repo, create a branch, and open a PR 🚀
