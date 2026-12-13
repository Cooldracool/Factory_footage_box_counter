# Conveyor Belt Monitoring System

Real-time computer vision pipeline for conveyor belt monitoring using **Ultralytics YOLO (nano)**, **ByteTrack**, and **Lucas-Kanade sparse optical flow**.

## Capabilities

1. **Object Counting (Total & Category-wise)**: Detects and tracks objects with persistent ByteTrack IDs, counting each unique object once across a configurable virtual line while maintaining category-wise counts (`detector` model classes or `appearance` visual categorization, plus a pluggable `PackageClassifier` interface).
2. **Individual Object Speed (m/s)**: Computes smoothed per-object physical speeds using tracked world coordinates and actual frame timestamps over a sliding time window.
3. **Conveyor Belt Speed (m/s)**: Independently estimates belt surface speed via object-masked Shi-Tomasi + bidirectional Lucas-Kanade optical flow projected onto the calibrated physical belt direction, with MAD outlier rejection and EMA smoothing (reporting `N/A` on insufficient texture/confidence).

## Project Structure

```text
GUARDEX1/
├── main.py                 # CLI entry point, capture loop, timestamping, pipeline orchestration
├── config.py               # Configuration dataclasses, validation, and JSON serialization
├── detector_tracker.py     # YOLO nano + ByteTrack wrapper
├── analytics.py            # Physical calibration (two-point, scale, homography), line crossing & object speeds
├── belt_speed.py           # Object-masked Lucas-Kanade belt speed estimator
├── visualizer.py           # OpenCV HUD, bounding boxes, counting line, ROI & optical flow overlays
├── requirements.txt        # Python dependencies
└── tests/                  # Unit & integration tests
```

## Setup

```bash
pip install -r requirements.txt
```

> Pretrained Ultralytics nano weights (`yolo11n.pt` by default) are downloaded automatically on first run if not already present locally.

## Usage

### 1. Video File (with Two-Point Interactive Calibration)

```bash
python main.py --source path/to/conveyor.mp4 --calibrate
```

Click two points of known physical distance on the belt plane, press `Enter`, and enter the distance in meters (or pass `--known-distance 1.0` upfront).

### 2. Video File (CLI Two-Point or Scale Calibration, Headless Output)

```bash
python main.py --source path/to/conveyor.mp4 --point-a 120 300 --point-b 520 300 --known-distance 1.0 --save-output output.mp4 --no-display
```

To enable HSV colour-based appearance categorization (`black_box`, `white_box`, `brown_box`, `other_box`) when using pretrained COCO weights instead of a custom-trained package model:

```bash
python main.py --source path/to/conveyor.mp4 --calibrate --classifier appearance
```

Or for top-down orthographic cameras with known `pixels_per_meter`:

```bash
python main.py --source path/to/conveyor.mp4 --pixels-per-meter 400 --show-flow
```

### 3. Live Webcam Feed

```bash
python main.py --source 0 --calibrate
```

Or with direct calibration and custom belt direction/ROI:

```bash
python main.py --source 0 --pixels-per-meter 350 --belt-direction 1 0 --line 0.5 0.1 0.5 0.9
```

### 4. Perspective Correction via Homography (`--config`)

For angled cameras where a single `pixels_per_meter` scalar is invalid, pass a JSON config (`--config config.json`) with `calibration.mode = "homography"` and at least 4 corresponding `(image_points, world_points_meters)` pairs on the belt plane:

```json
{
  "source": "path/to/conveyor.mp4",
  "calibration": {
    "mode": "homography",
    "image_points": [[200, 100], [600, 100], [750, 400], [50, 400]],
    "world_points_meters": [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]]
  },
  "belt": {
    "roi": [0.2, 0.25, 0.8, 0.85],
    "direction": [1.0, 0.0]
  }
}
```

## Interactive Keyboard Controls

- `q` / `Esc`: Quit
- `p` / `Space`: Pause / resume
- `f`: Toggle optical flow vector overlay

## Running Tests

```bash
pytest -v tests/
```
