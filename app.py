import io
import math
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="SonarGuard — Marine Debris MVP",
    page_icon="🌊",
    layout="wide",
)

# -----------------------------
# Styling
# -----------------------------
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.metric-card {
    border: 1px solid #d9e2ec;
    border-radius: 12px;
    padding: 14px;
    background: #f8fafc;
    margin-bottom: 10px;
}
.status-confirmed {
    background: #dcfce7;
    color: #166534;
    border-radius: 10px;
    padding: 12px;
    font-weight: 700;
    text-align: center;
}
.status-uncertain {
    background: #fef3c7;
    color: #92400e;
    border-radius: 10px;
    padding: 12px;
    font-weight: 700;
    text-align: center;
}
.small-note {color:#64748b; font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Image utilities
# -----------------------------
def load_image(uploaded_file):
    data = uploaded_file.read()
    pil = Image.open(io.BytesIO(data)).convert("RGB")
    return np.array(pil)


def normalize_gray(gray):
    # Robust normalization using percentiles.
    lo, hi = np.percentile(gray, [2, 98])
    if hi <= lo:
        return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    out = np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255)
    return out.astype(np.uint8)


def preprocess(image_rgb):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = normalize_gray(gray)

    # Mild denoising while retaining edges.
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    return gray, enhanced


def candidate_detection(image_rgb, sensitivity=55):
    """
    Lightweight no-model detector for an MVP.
    It identifies compact/high-contrast regions and scores them.
    This is NOT a trained debris classifier.
    """
    gray, enhanced = preprocess(image_rgb)
    h, w = gray.shape

    # Ignore a small border where sonar artifacts are common.
    mask = np.zeros_like(gray)
    x0, x1 = int(0.03 * w), int(0.97 * w)
    y0, y1 = int(0.05 * h), int(0.95 * h)
    mask[y0:y1, x0:x1] = 255

    # Bright-object candidates.
    percentile = np.percentile(enhanced[mask > 0], sensitivity)
    thresh_val = max(80, int(percentile))
    _, binary = cv2.threshold(enhanced, thresh_val, 255, cv2.THRESH_BINARY)
    binary = cv2.bitwise_and(binary, mask)

    # Clean small speckle.
    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = max(80, int(h * w * 0.00035))
    max_area = h * w * 0.08
    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 12 or bh < 8:
            continue

        aspect = max(bw / max(bh, 1), bh / max(bw, 1))
        perimeter = cv2.arcLength(contour, True)
        circularity = 0 if perimeter == 0 else 4 * math.pi * area / (perimeter * perimeter)

        # Score favors reasonable compactness and contrast.
        roi = enhanced[y:y+bh, x:x+bw]
        contrast = float(np.std(roi)) if roi.size else 0.0
        area_ratio = area / (h * w)

        score = (
            0.45 * min(contrast / 70.0, 1.0)
            + 0.30 * min(circularity / 0.8, 1.0)
            + 0.25 * min(area_ratio / 0.01, 1.0)
        )
        confidence = int(np.clip(50 + score * 48, 50, 98))

        candidates.append({
            "bbox": (x, y, bw, bh),
            "area": area,
            "contrast": contrast,
            "circularity": circularity,
            "confidence": confidence,
        })

    # Keep the strongest few candidates.
    candidates.sort(key=lambda c: c["confidence"], reverse=True)
    return gray, enhanced, candidates[:5]


def shadow_metrics(gray, bbox):
    """
    Heuristic acoustic-shadow proxy:
    samples a region immediately behind the detected object along +x.
    For a real sonar system, shadow direction should use sonar geometry/heading.
    """
    x, y, w, h = bbox
    H, W = gray.shape

    # Assume shadow extends to the right for this MVP.
    shadow_len = max(12, int(w * 2.2))
    sx0 = min(W - 1, x + w)
    sx1 = min(W, sx0 + shadow_len)
    sy0 = max(0, y + int(0.15 * h))
    sy1 = min(H, y + int(1.05 * h))

    if sx1 <= sx0 or sy1 <= sy0:
        return 0.0, None, None

    shadow = gray[sy0:sy1, sx0:sx1]
    obj = gray[max(0, y):min(H, y+h), max(0, x):min(W, x+w)]

    shadow_mean = float(np.mean(shadow)) if shadow.size else 0.0
    obj_mean = float(np.mean(obj)) if obj.size else 0.0

    # Compare with a local reference strip above/below the shadow.
    rx0 = sx0
    rx1 = sx1
    ref_parts = []
    if sy0 - (sy1-sy0) >= 0:
        ref_parts.append(gray[sy0-(sy1-sy0):sy0, rx0:rx1])
    if sy1 + (sy1-sy0) <= H:
        ref_parts.append(gray[sy1:sy1+(sy1-sy0), rx0:rx1])

    if ref_parts:
        ref = np.concatenate([p.reshape(-1) for p in ref_parts if p.size])
        ref_mean = float(np.mean(ref)) if ref.size else shadow_mean
    else:
        ref_mean = float(np.mean(gray)) if gray.size else shadow_mean

    # Ratio is a normalized "shadow strength" proxy, not a physical sonar quantity.
    darkness = max(0.0, (ref_mean - shadow_mean) / max(ref_mean, 1.0))
    ratio = float(np.clip(darkness, 0.0, 1.0))

    return ratio, (sx0, sy0, sx1, sy1), (obj_mean, shadow_mean, ref_mean)


def draw_detection(image_rgb, bbox, confidence, shadow_box=None, confirmed=False):
    out = image_rgb.copy()
    x, y, w, h = bbox

    # Object box.
    color = (34, 197, 94) if confirmed else (245, 158, 11)
    cv2.rectangle(out, (x, y), (x+w, y+h), color, 3)

    label = f"Candidate {confidence}%"
    cv2.rectangle(out, (x, max(0, y-28)), (x + max(130, len(label)*9), y), color, -1)
    cv2.putText(
        out, label, (x+7, max(20, y-8)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2, cv2.LINE_AA
    )

    if shadow_box:
        sx0, sy0, sx1, sy1 = shadow_box
        # Semi-transparent overlay.
        overlay = out.copy()
        cv2.rectangle(overlay, (sx0, sy0), (sx1, sy1), (59, 130, 246), -1)
        out = cv2.addWeighted(overlay, 0.22, out, 0.78, 0)
        cv2.rectangle(out, (sx0, sy0), (sx1, sy1), (59, 130, 246), 2)
        cv2.putText(
            out, "Shadow region", (sx0+5, max(18, sy0+18)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (59,130,246), 2, cv2.LINE_AA
        )

    return out


# -----------------------------
# App
# -----------------------------
st.title("🌊 SonarGuard — Marine Debris & Anomaly Detection")
st.caption("Minimal Viable Prototype • Side-Scan Sonar • Detect → Verify → Explain")

with st.sidebar:
    st.header("⚙️ Detection settings")
    sensitivity = st.slider(
        "Candidate sensitivity",
        min_value=45, max_value=75, value=55, step=1,
        help="Lower values produce more candidate regions."
    )
    confidence_threshold = st.slider(
        "Confirmation threshold (%)",
        min_value=50, max_value=95, value=72, step=1
    )
    shadow_threshold = st.slider(
        "Shadow evidence threshold",
        min_value=0.10, max_value=0.90, value=0.35, step=0.05
    )
    st.divider()
    st.info(
        "MVP mode uses OpenCV heuristics so it runs without a trained YOLO model. "
        "Replace the detector function with a trained model when your dataset is ready."
    )

uploaded = st.file_uploader(
    "Upload a side-scan sonar image",
    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
)

if uploaded is None:
    st.markdown("""
    ### Quick demo
    Upload a sonar image above to start.

    **MVP output:** original image → candidate detection → acoustic-shadow proxy → evidence panel.
    """)
    st.stop()

image_rgb = load_image(uploaded)

with st.spinner("Processing sonar image..."):
    gray, enhanced, candidates = candidate_detection(image_rgb, sensitivity)

if not candidates:
    st.warning(
        "No strong candidate region was found. Try lowering Candidate sensitivity "
        "or upload a higher-contrast sonar image."
    )
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Sonar Image")
        st.image(image_rgb, use_container_width=True)
    with col2:
        st.subheader("Preprocessed Image")
        st.image(enhanced, use_container_width=True, clamp=True)
    st.stop()

# Select strongest candidate.
best = candidates[0]
bbox = best["bbox"]
shadow_ratio, shadow_box, raw_shadow_values = shadow_metrics(gray, bbox)

confidence = best["confidence"]

# Combined verification score.
verification_score = 0.65 * (confidence / 100.0) + 0.35 * shadow_ratio
confirmed = (
    confidence >= confidence_threshold
    and shadow_ratio >= shadow_threshold
)

status = "CONFIRMED" if confirmed else "UNCERTAIN"

output = draw_detection(
    image_rgb,
    bbox,
    confidence,
    shadow_box,
    confirmed
)

# -----------------------------
# Main visual area
# -----------------------------
st.subheader("🔎 Detection & Verification")

left, right = st.columns(2)

with left:
    st.markdown("**Original Sonar Image**")
    st.image(image_rgb, use_container_width=True)

with right:
    st.markdown("**Detected Output**")
    st.image(output, use_container_width=True)

# -----------------------------
# Evidence panel
# -----------------------------
st.subheader("🧾 Evidence Panel")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Detection Confidence", f"{confidence}%")

with c2:
    st.metric("Shadow Strength", f"{shadow_ratio:.2f}")

with c3:
    x, y, w, h = bbox
    st.metric("Candidate Size", f"{w} × {h} px")

with c4:
    st.metric("Verification Score", f"{verification_score*100:.0f}%")

if confirmed:
    st.markdown(
        '<div class="status-confirmed">🟢 CONFIRMED — Model confidence and shadow evidence agree</div>',
        unsafe_allow_html=True
    )
else:
    st.markdown(
        '<div class="status-uncertain">🟡 UNCERTAIN — Send for human review</div>',
        unsafe_allow_html=True
    )

st.markdown("### Why was it flagged?")

reason_col1, reason_col2 = st.columns(2)

with reason_col1:
    st.write(
        f"• **Object evidence:** contrast score = {best['contrast']:.1f}"
    )
    st.write(
        f"• **Shape evidence:** circularity = {best['circularity']:.2f}"
    )
    st.write(
        f"• **Shadow evidence:** strength = {shadow_ratio:.2f}"
    )

with reason_col2:
    if raw_shadow_values:
        obj_mean, shadow_mean, ref_mean = raw_shadow_values
        st.write(f"• Object brightness = {obj_mean:.1f}")
        st.write(f"• Shadow brightness = {shadow_mean:.1f}")
        st.write(f"• Local reference brightness = {ref_mean:.1f}")

st.caption(
    "⚠️ The shadow value is a prototype proxy based on image intensity. "
    "A production system should use sonar range/heading metadata and a calibrated shadow-geometry model."
)

# -----------------------------
# Candidate list
# -----------------------------
with st.expander("View all detected candidates"):
    rows = []
    for i, cand in enumerate(candidates, 1):
        sr, _, _ = shadow_metrics(gray, cand["bbox"])
        rows.append({
            "Candidate": i,
            "Confidence (%)": cand["confidence"],
            "Shadow strength": round(sr, 2),
            "Area (px²)": int(cand["area"]),
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

# -----------------------------
# Export
# -----------------------------
st.subheader("📤 Export Evidence")

report = {
    "filename": uploaded.name,
    "candidate_bbox": list(map(int, bbox)),
    "detection_confidence": int(confidence),
    "shadow_strength": round(float(shadow_ratio), 3),
    "verification_score": round(float(verification_score), 3),
    "flag_status": status,
    "note": "Prototype evidence; shadow strength is an image-intensity proxy."
}

st.download_button(
    "Download JSON evidence",
    data=__import__("json").dumps(report, indent=2),
    file_name="sonar_detection_evidence.json",
    mime="application/json",
)

st.markdown(
    '<p class="small-note">Prototype architecture: Streamlit + OpenCV. '
    'A trained YOLO detector can be plugged into the candidate_detection() stage later.</p>',
    unsafe_allow_html=True
)
