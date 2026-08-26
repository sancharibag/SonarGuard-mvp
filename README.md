# SonarGuard — Marine Debris Detection MVP

A runnable Streamlit prototype for an SIH-style demonstration of:

**Side-Scan Sonar → Quality/Preprocessing → Candidate Detection → Shadow Verification → Evidence → Confirmed/Uncertain**

## 1. Install

Use Python 3.10 or newer.

```bash
python -m venv .venv
```

### Windows

```bash
.venv\\Scripts\\activate
pip install -r requirements.txt
```

### macOS/Linux

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Run

```bash
streamlit run app.py
```

The browser will open the MVP dashboard.

## 3. How the current MVP works

The prototype intentionally does **not** require a trained YOLO model.

It uses OpenCV to:

1. Normalize sonar intensity
2. Reduce noise
3. Improve local contrast with CLAHE
4. Generate high-contrast candidate regions
5. Draw a bounding box around the strongest candidate
6. Estimate a prototype acoustic-shadow strength from image brightness
7. Combine detection confidence and shadow evidence
8. Return:
   - Confirmed
   - Uncertain / Human Review

## 4. Important limitation

This is a **prototype detector**, not a validated marine-debris classifier.

The current shadow calculation assumes the shadow extends to the right. In a real side-scan sonar system, the direction and scale should come from sonar geometry and metadata such as range, heading, resolution and timestamp.

For the final system, replace the OpenCV candidate detector with a trained YOLO-family model and use a calibrated shadow/geometry verification module.

## 5. Demo flow for judges

Upload a sonar image and show:

- Original sonar image
- Detected output with bounding box
- Blue shadow region
- Detection confidence
- Shadow strength
- Verification score
- Confirmed / Uncertain status
- JSON evidence export

## 6. Plugging in YOLO later

The cleanest upgrade is to replace `candidate_detection()` with a YOLO inference function that returns:

```text
bbox
confidence
class
```

The rest of the UI and evidence panel can remain largely unchanged.

## 7. Suggested presentation claim

Say:

> "Our MVP demonstrates the complete Detect–Verify–Explain workflow. The current prototype uses lightweight computer vision for fast validation, while the detector can be replaced by a trained YOLO model when a labeled sonar dataset is available."

Do not claim that the current OpenCV heuristic is a trained AI model.
