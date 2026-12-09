import base64
import io
import math
import os
import threading
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, jsonify, request
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageOps


import utils.transport
import utils.session
app = Flask(__name__)

mp_pose = mp.solutions.pose  # used only for the PoseLandmark index enum

# The SAME model file the browser version (vercel-web/measure-engine.js) loads,
# so the Python server and the Vercel site give the same measurements.
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
)
POSE_MODEL_PATH = os.environ.get(
    "POSE_MODEL_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "pose_landmarker_heavy.task"),
)


def _ensure_pose_model():
    if not os.path.exists(POSE_MODEL_PATH):
        os.makedirs(os.path.dirname(POSE_MODEL_PATH), exist_ok=True)
        print(f"Downloading pose model -> {POSE_MODEL_PATH}")
        tmp = POSE_MODEL_PATH + ".part"
        urllib.request.urlretrieve(POSE_MODEL_URL, tmp)
        os.replace(tmp, POSE_MODEL_PATH)
    return POSE_MODEL_PATH


# Stateless IMAGE-mode landmarker: identical input always gives identical output.
_pose_lock = threading.Lock()
_pose_model = mp_vision.PoseLandmarker.create_from_options(
    mp_vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=_ensure_pose_model()),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        output_segmentation_masks=True,
    )
)

DEFAULT_HEIGHT_CM = 170.0

# Clothing radial thickness compensation (cm deducted from measured silhouette width/depth)
CLOTHING_DEDUCTION_CM = {
    "fitted": 0.0,     # Tight/fitted t-shirt & fitted pants
    "regular": 0.8,    # Normal casual shirt & trousers
    "thick": 2.0,      # Sweater / hoodie / loose garment
}

# Anatomical fallback depth/width ratios (used only when side photo is not uploaded)
FALLBACK_DEPTH_RATIO = {
    "neck": 0.96,
    "chest": 0.72,
    "waist": 0.76,
    "hip": 0.68,
    "thigh": 0.98,
}


def decode_image_exif_safe(raw_bytes):
    """Decode uploaded image bytes respecting EXIF orientation (important for phone photos)."""
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        rgb = np.array(pil_img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(raw_bytes, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def resize_for_inference(frame, max_dim=1600):
    """Cap very large images deterministically for consistent speed and memory."""
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return frame
    scale = max_dim / float(longest)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def run_pose_and_segmentation(frame):
    """Run stateless MediaPipe Pose + Segmentation deterministically."""
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    with _pose_lock:
        results = _pose_model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    if not results.pose_landmarks or not results.segmentation_masks:
        return None, None, None

    seg = np.array(results.segmentation_masks[0].numpy_view(), dtype=np.float32)
    if seg.ndim == 3:
        seg = seg[:, :, 0]
    mask = (seg > 0.5).astype(np.uint8)

    # Keep only the largest connected person component to remove background speckles
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        largest_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest_idx).astype(np.uint8)

    # Gentle morphological close to seal tiny internal pinholes without inflating edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return results.pose_landmarks[0], mask, seg


def lm_point(landmarks, landmark_enum, w, h):
    p = landmarks[landmark_enum.value]
    return np.array([p.x * w, p.y * h], dtype=np.float64), float(p.visibility), p


def is_in_frame(p_raw, min_vis=0.5, margin=0.015):
    return (
        p_raw.visibility >= min_vis
        and -margin <= p_raw.x <= 1.0 + margin
        and -margin <= p_raw.y <= 1.0 - margin
    )


def estimate_scale_cm_per_px(landmarks, mask, height_cm):
    """
    Estimate cm/px using anthropometric head-to-floor ratios.
    Returns (cm_per_px, tier_name, debug_dict, warnings_list).
    """
    h, w = mask.shape
    warnings = []

    nose, _, nose_raw = lm_point(landmarks, mp_pose.PoseLandmark.NOSE, w, h)
    le, _, le_raw = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_EYE, w, h)
    re, _, re_raw = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_EYE, w, h)
    lh, _, lh_raw = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_HIP, w, h)
    rh, _, rh_raw = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_HIP, w, h)
    lk, _, lk_raw = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_KNEE, w, h)
    rk, _, rk_raw = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_KNEE, w, h)
    la, _, la_raw = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_ANKLE, w, h)
    ra, _, ra_raw = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_ANKLE, w, h)

    eye_y = (le[1] + re[1]) / 2.0

    # Find top of head in the mask within a vertical band around the nose (ignores raised hands)
    band_half = max(30, int(w * 0.14))
    x0 = max(0, int(round(nose[0])) - band_half)
    x1 = min(w, int(round(nose[0])) + band_half)
    head_ys = np.where(mask[:, x0:x1] > 0)[0]
    top_y = float(head_ys.min()) if len(head_ys) else max(0.0, eye_y - 0.064 * h)

    head_clipped = top_y <= 2.0
    if head_clipped:
        warnings.append("ছবির উপরে মাথা কিছুটা কেটে গেছে—সম্পূর্ণ মাথা ফ্রেমে রাখলে মাপ আরও নিখুঁত হবে।")

    # Tier 1: Full body (at least one ankle clearly visible inside frame)
    ankles_visible = []
    if is_in_frame(la_raw, min_vis=0.45):
        ankles_visible.append(la[1])
    if is_in_frame(ra_raw, min_vis=0.45):
        ankles_visible.append(ra[1])

    if ankles_visible:
        ankle_y = float(np.mean(ankles_visible))
        est_eye = (ankle_y - eye_y) / 0.892
        if not head_clipped:
            est_top = (ankle_y - top_y) / 0.956
            # If wearing a tall hat/beanie, top_y can be inflated; cap divergence from eye estimate
            if abs(est_top - est_eye) / max(est_eye, 1.0) > 0.06:
                person_h_px = 0.75 * est_eye + 0.25 * est_top
            else:
                person_h_px = 0.5 * (est_eye + est_top)
        else:
            person_h_px = est_eye

        return height_cm / person_h_px, "full_body", {
            "person_height_px": round(person_h_px, 1),
            "top_y": round(top_y, 1),
            "ankle_y": round(ankle_y, 1),
        }, warnings

    # Tier 2: Cropped below knees (knees visible inside frame)
    knees_visible = []
    if is_in_frame(lk_raw, min_vis=0.45):
        knees_visible.append(lk[1])
    if is_in_frame(rk_raw, min_vis=0.45):
        knees_visible.append(rk[1])

    if knees_visible:
        knee_y = float(np.mean(knees_visible))
        est_eye = (knee_y - eye_y) / 0.680
        if not head_clipped:
            est_top = (knee_y - top_y) / 0.745
            person_h_px = 0.5 * (est_eye + est_top)
        else:
            person_h_px = est_eye
        warnings.append(
            "ছবিতে পা/গোড়ালি কেটে গেছে—মাপ আনুমানিক স্কেল থেকে হিসাব করা হয়েছে। "
            "নিখুঁত দর্জি মাপের জন্য মাথা থেকে পা পর্যন্ত পুরো শরীরের ছবি দিন।"
        )
        return height_cm / person_h_px, "knees_only", {
            "person_height_px": round(person_h_px, 1),
            "top_y": round(top_y, 1),
            "knee_y": round(knee_y, 1),
        }, warnings

    # Tier 3: Upper body only (hips visible)
    hip_y = (lh[1] + rh[1]) / 2.0
    est_eye = (hip_y - eye_y) / 0.450
    if not head_clipped:
        est_top = (hip_y - top_y) / 0.515
        person_h_px = 0.5 * (est_eye + est_top)
    else:
        person_h_px = est_eye
    warnings.append(
        "ছবিতে কোমরের নিচের অংশ নেই—উচ্চতা স্কেলিং অনেকটা আনুমানিক হয়েছে। "
        "সঠিক মাপের জন্য অবশ্যই মাথা থেকে পা পর্যন্ত পুরো ছবি দিন।"
    )
    return height_cm / max(person_h_px, 1.0), "upper_only", {
        "person_height_px": round(person_h_px, 1),
        "top_y": round(top_y, 1),
        "hip_y": round(hip_y, 1),
    }, warnings


def subpixel_run_at_y(mask, seg, y, cx, search_radius=45):
    """Return sub-pixel (left_x, right_x) of the contiguous foreground run near cx at row y."""
    h, w = mask.shape
    yi = int(np.clip(round(y), 0, h - 1))
    ci = int(np.clip(round(cx), 0, w - 1))
    row = mask[yi]

    if row[ci] == 0:
        xs = np.where(row > 0)[0]
        if len(xs) == 0:
            return None, None
        nearest = xs[int(np.argmin(np.abs(xs - ci)))]
        if abs(int(nearest) - ci) > search_radius:
            return None, None
        ci = int(nearest)

    l = ci
    while l > 0 and row[l - 1] > 0:
        l -= 1
    r = ci
    while r < w - 1 and row[r + 1] > 0:
        r += 1

    # Sub-pixel linear interpolation on the soft segmentation mask at 0.5 threshold
    lf = float(l)
    if l > 0:
        v0, v1 = float(seg[yi, l - 1]), float(seg[yi, l])
        if v1 > v0:
            lf = (l - 1) + np.clip((0.5 - v0) / (v1 - v0), 0.0, 1.0)

    rf = float(r)
    if r < w - 1:
        v0, v1 = float(seg[yi, r]), float(seg[yi, r + 1])
        if v0 > v1:
            rf = r + np.clip((v0 - 0.5) / (v0 - v1), 0.0, 1.0)

    return lf, rf


def arm_x_at_y(shoulder, elbow, wrist, y):
    """Interpolate arm centerline x-coordinate at vertical position y."""
    for a, b in ((shoulder, elbow), (elbow, wrist)):
        y_min, y_max = min(a[1], b[1]), max(a[1], b[1])
        if y_min <= y <= y_max and abs(b[1] - a[1]) > 1e-3:
            t = (y - a[1]) / (b[1] - a[1])
            return float(a[0] + t * (b[0] - a[0]))
    return None


def front_torso_span(mask, seg, landmarks, y, px_per_cm):
    """
    Measure pure torso [left_x, right_x] at row y in front view,
    automatically stripping arms if they touch the torso.
    """
    h, w = mask.shape
    ls, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_SHOULDER, w, h)
    rs, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_SHOULDER, w, h)
    le, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_ELBOW, w, h)
    re, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_ELBOW, w, h)
    lw, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_WRIST, w, h)
    rw, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_WRIST, w, h)
    lh, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_HIP, w, h)
    rh, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_HIP, w, h)

    sh_y = (ls[1] + rs[1]) / 2.0
    hp_y = (lh[1] + rh[1]) / 2.0
    t = float(np.clip((y - sh_y) / max(hp_y - sh_y, 1.0), 0.0, 1.0))
    cx = (1.0 - t) * ((ls[0] + rs[0]) / 2.0) + t * ((lh[0] + rh[0]) / 2.0)

    lf, rf = subpixel_run_at_y(mask, seg, y, cx)
    if lf is None:
        return None, None

    arm1 = arm_x_at_y(ls, le, lw, y)
    arm2 = arm_x_at_y(rs, re, rw, y)

    # Anatomically plausible half-arm radius (upper arm vs forearm)
    is_upper_arm = y < (le[1] + re[1]) / 2.0
    min_r = (3.2 if is_upper_arm else 2.4) * px_per_cm
    max_r = (7.2 if is_upper_arm else 5.2) * px_per_cm

    for ax in (arm1, arm2):
        if ax is None:
            continue
        if ax > cx and rf > ax:
            r_arm = float(np.clip(rf - ax, min_r, max_r))
            rf = min(rf, ax - r_arm)
        elif ax < cx and lf < ax:
            r_arm = float(np.clip(ax - lf, min_r, max_r))
            lf = max(lf, ax + r_arm)

    if rf <= lf:
        return None, None
    return lf, rf


def median_front_torso_span(mask, seg, landmarks, y_center, half_band_px, px_per_cm):
    """Sample multiple nearby rows and return robust median (left_x, right_x, width_px)."""
    ys = np.linspace(y_center - half_band_px, y_center + half_band_px, 7)
    spans = []
    for y in ys:
        lf, rf = front_torso_span(mask, seg, landmarks, y, px_per_cm)
        if lf is not None:
            spans.append((lf, rf, rf - lf))
    if not spans:
        return None, None, None
    spans.sort(key=lambda item: item[2])
    return spans[len(spans) // 2]


def analyze_side_depths(mask, seg, landmarks, cm_per_px):
    """
    Extract real torso front-to-back depth (cm) at neck, chest, waist, hip, thigh
    from the side-view photo, detecting & mitigating forward-arm occlusion at the waist.
    """
    h, w = mask.shape
    px_per_cm = 1.0 / cm_per_px
    warnings = []
    overlay_lines = []

    nose, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.NOSE, w, h)
    lear, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_EAR, w, h)
    rear, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_EAR, w, h)
    ml, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.MOUTH_LEFT, w, h)
    mr, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.MOUTH_RIGHT, w, h)
    ls, lsv, _ = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_SHOULDER, w, h)
    rs, rsv, _ = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_SHOULDER, w, h)
    le, lev, _ = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_ELBOW, w, h)
    re, rev, _ = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_ELBOW, w, h)
    lw, lwv, _ = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_WRIST, w, h)
    rw, rwv, _ = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_WRIST, w, h)
    lh, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_HIP, w, h)
    rh, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_HIP, w, h)
    lk, lkv, lk_raw = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_KNEE, w, h)
    rk, rkv, rk_raw = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_KNEE, w, h)

    sh_y = (ls[1] + rs[1]) / 2.0
    hp_y = (lh[1] + rh[1]) / 2.0
    torso_h = max(hp_y - sh_y, 1.0)
    sh_x = (ls[0] + rs[0]) / 2.0
    hp_x = (lh[0] + rh[0]) / 2.0

    ear_x = (lear[0] + rear[0]) / 2.0
    facing = 1.0 if nose[0] >= ear_x else -1.0  # +1 facing right, -1 facing left

    # Visible arm (closer to camera)
    if (rev + rwv) >= (lev + lwv):
        vis_wr = rw
    else:
        vis_wr = lw

    def side_span(y):
        t = float(np.clip((y - sh_y) / torso_h, 0.0, 1.0))
        cx = (1.0 - t) * sh_x + t * hp_x
        return subpixel_run_at_y(mask, seg, y, cx, search_radius=60)

    def median_side_span(y_center, band_px):
        ys = np.linspace(y_center - band_px, y_center + band_px, 7)
        spans = []
        for y in ys:
            lf, rf = side_span(y)
            if lf is not None:
                spans.append((lf, rf, rf - lf))
        if not spans:
            return None, None, None
        spans.sort(key=lambda item: item[2])
        return spans[len(spans) // 2]

    depths = {}
    band = max(4.0, torso_h * 0.025)

    # Neck side depth: minimum span between chin and trapezius (22%-65% from mouth to shoulder)
    mouth_y = (ml[1] + mr[1]) / 2.0
    neck_ys = np.linspace(mouth_y + 0.22 * (sh_y - mouth_y), mouth_y + 0.65 * (sh_y - mouth_y), 11)
    neck_spans = []
    for ny in neck_ys:
        lf, rf = side_span(ny)
        if lf is not None:
            neck_spans.append((ny, lf, rf, rf - lf))
    if neck_spans:
        best_neck = min(neck_spans, key=lambda s: s[3])
        depths["neck"] = best_neck[3] * cm_per_px
        overlay_lines.append(("Neck", best_neck[0], best_neck[1], best_neck[2], (255, 200, 0)))

    # Chest side depth (upper chest around 22% down from shoulder to hip)
    chest_y = sh_y + 0.22 * torso_h
    ch_l, ch_r, ch_w = median_side_span(chest_y, band)
    if ch_w is not None:
        depths["chest"] = ch_w * cm_per_px
        overlay_lines.append(("Chest", chest_y, ch_l, ch_r, (0, 210, 120)))

    # Hip side depth (around 100%-106% of shoulder-to-hip; arm separates here if held forward)
    hip_y = sh_y + 1.02 * torso_h
    hp_l, hp_r, hp_w = median_side_span(hip_y, band)
    if hp_w is not None:
        depths["hip"] = hp_w * cm_per_px
        overlay_lines.append(("Hip", hip_y, hp_l, hp_r, (255, 110, 80)))

    # Waist side depth (around 62% down from shoulder to hip)
    waist_y = sh_y + 0.62 * torso_h
    wa_l, wa_r, wa_w = median_side_span(waist_y, band)

    # Detect if arm is angled forward in front of the waist/belly
    wrist_forward_cm = (vis_wr[0] - hp_x) * facing * cm_per_px
    arm_occludes_waist = False
    if wa_w is not None and wrist_forward_cm > 6.0 and ch_w is not None and hp_w is not None:
        if facing > 0:
            expected_front = 0.5 * (ch_r + hp_r)
            if wa_r > expected_front + 2.5 * px_per_cm:
                arm_occludes_waist = True
                wa_r = expected_front
                wa_w = max(1.0, wa_r - wa_l)
        else:
            expected_front = 0.5 * (ch_l + hp_l)
            if wa_l < expected_front - 2.5 * px_per_cm:
                arm_occludes_waist = True
                wa_l = expected_front
                wa_w = max(1.0, wa_r - wa_l)

    if arm_occludes_waist:
        warnings.append(
            "পাশের ছবিতে হাত সামনের দিকে থাকায় কোমরের পাশের মাপ কিছুটা ঢেকে গিয়েছিল (স্বয়ংক্রিয়ভাবে সংশোধন করা হয়েছে)। "
            "সবচেয়ে নিখুঁত কোমরের মাপের জন্য পাশের ছবিতে হাত সোজা পাশে বা বুকের ওপর হালকা ভাঁজ করে রাখুন।"
        )

    if wa_w is not None:
        depths["waist"] = wa_w * cm_per_px
        overlay_lines.append(("Waist", waist_y, wa_l, wa_r, (0, 180, 255)))

    # Thigh side depth (25% down from hip to knee)
    if is_in_frame(lk_raw, min_vis=0.45) or is_in_frame(rk_raw, min_vis=0.45):
        kn_y = rk[1] if rkv >= lkv else lk[1]
        kn_x = rk[0] if rkv >= lkv else lk[0]
        thigh_y = hp_y + 0.25 * (kn_y - hp_y)
        thigh_cx = hp_x + 0.25 * (kn_x - hp_x)
        th_l, th_r = subpixel_run_at_y(mask, seg, thigh_y, thigh_cx, search_radius=60)
        if th_l is not None:
            depths["thigh"] = (th_r - th_l) * cm_per_px
            overlay_lines.append(("Thigh", thigh_y, th_l, th_r, (200, 120, 255)))

    return depths, overlay_lines, warnings


def ramanujan_ellipse_circumference(width_cm, depth_cm):
    """High-accuracy Ramanujan second approximation for ellipse perimeter."""
    a = max(width_cm, 0.1) / 2.0
    b = max(depth_cm, 0.1) / 2.0
    h = ((a - b) / (a + b)) ** 2
    return float(math.pi * (a + b) * (1.0 + (3.0 * h) / (10.0 + math.sqrt(max(0.0, 4.0 - 3.0 * h)))))


def render_overlay_base64(frame, mask, lines, points=None, max_width=520):
    """Draw detected silhouette contour and measurement lines for visual tailor verification."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (60, 210, 140), max(2, int(round(w / 320))))

    thick = max(2, int(round(w / 260)))
    font_scale = max(0.55, w / 1100.0)
    for label, y, x1, x2, color in lines:
        yi = int(round(y))
        x1i, x2i = int(round(x1)), int(round(x2))
        cv2.line(vis, (x1i, yi), (x2i, yi), color, thick)
        cv2.circle(vis, (x1i, yi), thick + 2, color, -1)
        cv2.circle(vis, (x2i, yi), thick + 2, color, -1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        tx = int(np.clip((x1i + x2i) // 2 - tw // 2, 6, max(6, w - tw - 10)))
        ty = max(th + 8, yi - 8)
        cv2.rectangle(vis, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (20, 24, 28), -1)
        cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2, cv2.LINE_AA)

    if points:
        for pt_a, pt_b, color in points:
            cv2.line(
                vis,
                (int(round(pt_a[0])), int(round(pt_a[1]))),
                (int(round(pt_b[0])), int(round(pt_b[1]))),
                color,
                thick,
            )

    if w > max_width:
        scale = max_width / float(w)
        vis = cv2.resize(vis, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def validate_front_landmarks(landmarks, w, h):
    """Validate that front image contains a clear standing person with upper body & hips."""
    required = [
        mp_pose.PoseLandmark.NOSE,
        mp_pose.PoseLandmark.LEFT_SHOULDER,
        mp_pose.PoseLandmark.RIGHT_SHOULDER,
        mp_pose.PoseLandmark.LEFT_ELBOW,
        mp_pose.PoseLandmark.RIGHT_ELBOW,
        mp_pose.PoseLandmark.LEFT_HIP,
        mp_pose.PoseLandmark.RIGHT_HIP,
    ]
    for lm_enum in required:
        p = landmarks[lm_enum.value]
        if p.visibility < 0.45 or p.x < -0.05 or p.x > 1.05 or p.y < -0.05 or p.y > 1.05:
            return False, "Couldn't detect full body. Please make sure your full body is visible."

    nose, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.NOSE, w, h)
    ls, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.LEFT_SHOULDER, w, h)
    rs, _, _ = lm_point(landmarks, mp_pose.PoseLandmark.RIGHT_SHOULDER, w, h)
    shoulder_w = abs(ls[0] - rs[0])
    head_to_sh = abs(((ls[1] + rs[1]) / 2.0) - nose[1])
    if shoulder_w < head_to_sh * 0.9:
        return False, "Please step back to show more of your upper body, not just your face."

    return True, "ok"


def compute_all_measurements(
    front_frame,
    front_lm,
    front_mask,
    front_seg,
    user_height_cm,
    clothing_type="fitted",
    side_data=None,
    side_failed=False,
):
    """Compute all tailor measurements from front (+ optional side) images."""
    fh, fw = front_mask.shape
    f_cm_per_px, front_tier, front_scale_dbg, warnings = estimate_scale_cm_per_px(
        front_lm, front_mask, user_height_cm
    )
    f_px_per_cm = 1.0 / f_cm_per_px

    deduct_cm = CLOTHING_DEDUCTION_CM.get(clothing_type, 0.0)

    ml, _, _ = lm_point(front_lm, mp_pose.PoseLandmark.MOUTH_LEFT, fw, fh)
    mr, _, _ = lm_point(front_lm, mp_pose.PoseLandmark.MOUTH_RIGHT, fw, fh)
    ls, _, _ = lm_point(front_lm, mp_pose.PoseLandmark.LEFT_SHOULDER, fw, fh)
    rs, _, _ = lm_point(front_lm, mp_pose.PoseLandmark.RIGHT_SHOULDER, fw, fh)
    le, _, _ = lm_point(front_lm, mp_pose.PoseLandmark.LEFT_ELBOW, fw, fh)
    re, _, _ = lm_point(front_lm, mp_pose.PoseLandmark.RIGHT_ELBOW, fw, fh)
    lw, lwv, _ = lm_point(front_lm, mp_pose.PoseLandmark.LEFT_WRIST, fw, fh)
    rw, rwv, _ = lm_point(front_lm, mp_pose.PoseLandmark.RIGHT_WRIST, fw, fh)
    lh, _, _ = lm_point(front_lm, mp_pose.PoseLandmark.LEFT_HIP, fw, fh)
    rh, _, _ = lm_point(front_lm, mp_pose.PoseLandmark.RIGHT_HIP, fw, fh)
    lk, lkv, lk_raw = lm_point(front_lm, mp_pose.PoseLandmark.LEFT_KNEE, fw, fh)
    rk, rkv, rk_raw = lm_point(front_lm, mp_pose.PoseLandmark.RIGHT_KNEE, fw, fh)
    la, lav, la_raw = lm_point(front_lm, mp_pose.PoseLandmark.LEFT_ANKLE, fw, fh)
    ra, rav, ra_raw = lm_point(front_lm, mp_pose.PoseLandmark.RIGHT_ANKLE, fw, fh)

    sh_y = (ls[1] + rs[1]) / 2.0
    hp_y = (lh[1] + rh[1]) / 2.0
    torso_h = max(hp_y - sh_y, 1.0)
    sh_cx = (ls[0] + rs[0]) / 2.0
    band = max(4.0, torso_h * 0.025)

    sh_angle_deg = abs(math.degrees(math.atan2(ls[1] - rs[1], ls[0] - rs[0])))
    if sh_angle_deg > 90:
        sh_angle_deg = 180.0 - sh_angle_deg
    if sh_angle_deg > 6.0:
        warnings.append("ছবিতে ক্যামেরা বা কাঁধ কিছুটা বাঁকা—সোজা হয়ে দাঁড়ালে এবং ফোন সোজা রাখলে মাপ আরও নিখুঁত হবে।")

    side_depths = {}
    side_overlay_b64 = None
    side_scale_cm_per_px = None
    side_used = False
    if side_data is not None:
        s_frame, s_lm, s_mask, s_seg = side_data
        side_scale_cm_per_px, _, _, side_scale_warns = estimate_scale_cm_per_px(
            s_lm, s_mask, user_height_cm
        )
        side_depths, side_lines, side_depth_warns = analyze_side_depths(
            s_mask, s_seg, s_lm, side_scale_cm_per_px
        )
        side_used = len(side_depths) > 0
        warnings.extend(side_depth_warns)
        if not warnings and side_scale_warns:
            warnings.extend(side_scale_warns)
        side_overlay_b64 = render_overlay_base64(s_frame, s_mask, side_lines)
    elif side_failed:
        warnings.append("পাশের ছবিতে শরীর পরিষ্কার শনাক্ত হয়নি—শুধু সামনের ছবি থেকে হিসাব করা হয়েছে।")
    else:
        warnings.append(
            "পাশের ছবি দেওয়া হয়নি—বুকের/কোমরের/হিপের ঘের অনুপাত থেকে অনুমান করা হয়েছে। "
            "নিখুঁত ঘেরের মাপের জন্য পাশের ছবিও দিন।"
        )

    measurements = {}
    front_lines = []
    front_segments = []

    def apply_clothing(val_cm, factor=1.0):
        return max(5.0, val_cm - deduct_cm * factor)

    # 1. NECK (minimum width between chin and trapezius: 22%-65% from mouth to shoulder)
    mouth_y = (ml[1] + mr[1]) / 2.0
    neck_ys = np.linspace(mouth_y + 0.22 * (sh_y - mouth_y), mouth_y + 0.65 * (sh_y - mouth_y), 11)
    neck_candidates = []
    for ny in neck_ys:
        lf, rf = subpixel_run_at_y(front_mask, front_seg, ny, sh_cx, search_radius=50)
        if lf is not None:
            neck_candidates.append((ny, lf, rf, rf - lf))
    if neck_candidates:
        best_neck = min(neck_candidates, key=lambda c: c[3])
        neck_w_cm = apply_clothing(best_neck[3] * f_cm_per_px, factor=0.25)
        front_lines.append(("Neck", best_neck[0], best_neck[1], best_neck[2], (255, 200, 0)))
    else:
        neck_w_cm = abs(ls[0] - rs[0]) * f_cm_per_px * 0.34

    raw_neck_d = side_depths.get("neck")
    if raw_neck_d is not None:
        neck_d_cm = float(np.clip(apply_clothing(raw_neck_d, factor=0.25), neck_w_cm * 0.85, neck_w_cm * 1.12))
    else:
        neck_d_cm = neck_w_cm * FALLBACK_DEPTH_RATIO["neck"]

    measurements["neck_width"] = round(neck_w_cm, 1)
    measurements["neck"] = round(ramanujan_ellipse_circumference(neck_w_cm, neck_d_cm), 1)

    # 2. SHOULDER WIDTH
    sh_lm_dist_cm = float(np.linalg.norm(ls - rs)) * f_cm_per_px
    sh_top_y = sh_y - 0.04 * torso_h
    sh_l, sh_r = subpixel_run_at_y(front_mask, front_seg, sh_top_y, sh_cx, search_radius=80)
    if sh_l is not None:
        sil_sh_cm = apply_clothing((sh_r - sh_l) * f_cm_per_px, factor=0.8)
        shoulder_cm = float(np.clip(sil_sh_cm, sh_lm_dist_cm * 1.14, sh_lm_dist_cm * 1.32))
        front_lines.append(("Shoulder", sh_top_y, sh_l, sh_r, (255, 165, 0)))
    else:
        shoulder_cm = sh_lm_dist_cm * 1.22
    measurements["shoulder_width"] = round(shoulder_cm, 1)

    # 3. CHEST / BUST
    chest_y = sh_y + 0.28 * torso_h
    ch_l, ch_r, ch_w_px = median_front_torso_span(front_mask, front_seg, front_lm, chest_y, band, f_px_per_cm)
    if ch_w_px is not None:
        chest_w_cm = apply_clothing(ch_w_px * f_cm_per_px, factor=1.0)
        front_lines.append(("Chest", chest_y, ch_l, ch_r, (0, 210, 120)))
    else:
        chest_w_cm = sh_lm_dist_cm * 0.92

    if "chest" in side_depths:
        chest_d_cm = apply_clothing(side_depths["chest"], factor=1.0)
        chest_d_cm = float(np.clip(chest_d_cm, chest_w_cm * 0.50, chest_w_cm * 1.05))
    else:
        chest_d_cm = chest_w_cm * FALLBACK_DEPTH_RATIO["chest"]

    measurements["chest_width"] = round(chest_w_cm, 1)
    measurements["chest_circumference"] = round(
        ramanujan_ellipse_circumference(chest_w_cm, chest_d_cm) * 1.02, 1
    )

    # 4. WAIST
    waist_y = sh_y + 0.62 * torso_h
    wa_l, wa_r, wa_w_px = median_front_torso_span(front_mask, front_seg, front_lm, waist_y, band, f_px_per_cm)
    if wa_w_px is not None:
        waist_w_cm = apply_clothing(wa_w_px * f_cm_per_px, factor=1.0)
        front_lines.append(("Waist", waist_y, wa_l, wa_r, (0, 180, 255)))
    else:
        waist_w_cm = float(np.linalg.norm(lh - rh)) * f_cm_per_px * 1.35

    if "waist" in side_depths:
        waist_d_cm = apply_clothing(side_depths["waist"], factor=1.0)
        waist_d_cm = float(np.clip(waist_d_cm, waist_w_cm * 0.50, waist_w_cm * 1.15))
    else:
        waist_d_cm = waist_w_cm * FALLBACK_DEPTH_RATIO["waist"]

    measurements["waist_width"] = round(waist_w_cm, 1)
    measurements["waist"] = round(ramanujan_ellipse_circumference(waist_w_cm, waist_d_cm), 1)

    # 5. HIP
    hip_y = sh_y + 1.02 * torso_h
    hp_l, hp_r, hp_w_px = median_front_torso_span(front_mask, front_seg, front_lm, hip_y, band, f_px_per_cm)
    if hp_w_px is not None:
        hip_w_cm = apply_clothing(hp_w_px * f_cm_per_px, factor=1.0)
        front_lines.append(("Hip", hip_y, hp_l, hp_r, (255, 110, 80)))
    else:
        hip_w_cm = float(np.linalg.norm(lh - rh)) * f_cm_per_px * 1.55

    if "hip" in side_depths:
        hip_d_cm = apply_clothing(side_depths["hip"], factor=1.0)
        hip_d_cm = float(np.clip(hip_d_cm, hip_w_cm * 0.48, hip_w_cm * 1.00))
    else:
        hip_d_cm = hip_w_cm * FALLBACK_DEPTH_RATIO["hip"]

    measurements["hip_width"] = round(hip_w_cm, 1)
    measurements["hip"] = round(ramanujan_ellipse_circumference(hip_w_cm, hip_d_cm) * 1.02, 1)

    # 6. ARM / SLEEVE LENGTH
    arm_lengths = []
    if lwv >= 0.45:
        l_arm = (float(np.linalg.norm(ls - le)) + float(np.linalg.norm(le - lw))) * f_cm_per_px
        arm_lengths.append(l_arm)
        front_segments.extend([(ls, le, (240, 240, 90)), (le, lw, (240, 240, 90))])
    if rwv >= 0.45:
        r_arm = (float(np.linalg.norm(rs - re)) + float(np.linalg.norm(re - rw))) * f_cm_per_px
        arm_lengths.append(r_arm)
        front_segments.extend([(rs, re, (240, 240, 90)), (re, rw, (240, 240, 90))])
    if arm_lengths:
        acromion_offset_cm = 0.11 * sh_lm_dist_cm
        measurements["arm_length"] = round(float(np.mean(arm_lengths)) + acromion_offset_cm, 1)

    # 7. SHIRT LENGTH
    hps_y = sh_y - 0.08 * torso_h
    shirt_hem_y = hp_y + 0.20 * torso_h
    measurements["shirt_length"] = round((shirt_hem_y - hps_y) * f_cm_per_px, 1)

    # 8. THIGH
    if is_in_frame(lk_raw, min_vis=0.45) and is_in_frame(rk_raw, min_vis=0.45):
        kn_y = (lk[1] + rk[1]) / 2.0
        thigh_y = hp_y + 0.28 * (kn_y - hp_y)
        l_th_cx = lh[0] + 0.28 * (lk[0] - lh[0])
        r_th_cx = rh[0] + 0.28 * (rk[0] - rh[0])

        l_span = subpixel_run_at_y(front_mask, front_seg, thigh_y, l_th_cx, search_radius=40)
        r_span = subpixel_run_at_y(front_mask, front_seg, thigh_y, r_th_cx, search_radius=40)

        thigh_w_cm = None
        if l_span[0] is not None and r_span[0] is not None:
            if abs(l_span[0] - r_span[0]) < 2.0 and abs(l_span[1] - r_span[1]) < 2.0:
                thigh_w_cm = apply_clothing(((l_span[1] - l_span[0]) / 2.0) * f_cm_per_px, factor=0.6)
                front_lines.append(("Thigh", thigh_y, l_span[0], (l_span[0] + l_span[1]) / 2.0, (200, 120, 255)))
            else:
                w1 = l_span[1] - l_span[0]
                w2 = r_span[1] - r_span[0]
                thigh_w_cm = apply_clothing(((w1 + w2) / 2.0) * f_cm_per_px, factor=0.6)
                front_lines.append(("Thigh", thigh_y, l_span[0], l_span[1], (200, 120, 255)))

        if thigh_w_cm is not None:
            if "thigh" in side_depths:
                thigh_d_cm = float(
                    np.clip(
                        apply_clothing(side_depths["thigh"], factor=0.6),
                        thigh_w_cm * 0.85,
                        thigh_w_cm * 1.08,
                    )
                )
            else:
                thigh_d_cm = thigh_w_cm * FALLBACK_DEPTH_RATIO["thigh"]
            measurements["thigh"] = round(thigh_w_cm, 1)
            measurements["thigh_circumference"] = round(
                ramanujan_ellipse_circumference(thigh_w_cm, thigh_d_cm), 1
            )

    # 9. TROUSER LENGTH
    ankles_y = []
    if is_in_frame(la_raw, min_vis=0.45):
        ankles_y.append(la[1])
    if is_in_frame(ra_raw, min_vis=0.45):
        ankles_y.append(ra[1])
    if ankles_y:
        ankle_y = float(np.mean(ankles_y))
        measurements["trouser_length"] = round((ankle_y - waist_y) * f_cm_per_px, 1)

    front_overlay_b64 = render_overlay_base64(front_frame, front_mask, front_lines, front_segments)

    if front_tier == "full_body" and side_used and sh_angle_deg <= 6.0:
        confidence = "high"
    elif front_tier == "full_body":
        confidence = "medium"
    else:
        confidence = "low"

    debug_info = {
        "scale_factor": round(float(f_cm_per_px), 5),
        "side_scale_factor": round(float(side_scale_cm_per_px), 5) if side_scale_cm_per_px else None,
        "user_height_cm": float(user_height_cm),
        "clothing_type": clothing_type,
        "side_photo_used": side_used,
        "calibration_tier": front_tier,
        "confidence": confidence,
        "deterministic": True,
        "runtime": "python",
        **front_scale_dbg,
    }

    preview = {
        "front": front_overlay_b64,
        "side": side_overlay_b64,
    }

    return measurements, debug_info, warnings, preview


@app.route("/upload_images", methods=["POST"])
@app.route("/measurements", methods=["POST"])
def upload_images():
    front_file = request.files.get("front") or request.files.get("front_image")
    if front_file is None:
        return jsonify({"error": "Missing front image for reference."}), 400

    front_frame = decode_image_exif_safe(front_file.read())
    if front_frame is None:
        return jsonify({"error": "You arent providing images correctly. Please try again."}), 400
    front_frame = resize_for_inference(front_frame)

    front_lm, front_mask, front_seg = run_pose_and_segmentation(front_frame)
    if front_lm is None:
        return jsonify({
            "error": "No person detected. Please make sure you're clearly visible in the frame.",
            "pose": "front",
            "code": "NO_PERSON",
        }), 400

    fh, fw = front_frame.shape[:2]
    is_valid, error_msg = validate_front_landmarks(front_lm, fw, fh)
    if not is_valid:
        return jsonify({"error": error_msg, "pose": "front", "code": "INVALID_POSE"}), 400

    raw_height = request.form.get("height_cm") or request.form.get("user_height_cm")
    try:
        user_height_cm = float(raw_height) if raw_height else DEFAULT_HEIGHT_CM
        if not (80.0 <= user_height_cm <= 250.0):
            user_height_cm = DEFAULT_HEIGHT_CM
    except ValueError:
        user_height_cm = DEFAULT_HEIGHT_CM

    clothing_type = (request.form.get("clothing_type") or "fitted").strip().lower()
    if clothing_type not in CLOTHING_DEDUCTION_CM:
        clothing_type = "fitted"

    side_file = request.files.get("left_side") or request.files.get("side_image")
    side_data = None
    side_failed = False
    if side_file is not None:
        side_frame = decode_image_exif_safe(side_file.read())
        side_failed = True
        if side_frame is not None:
            side_frame = resize_for_inference(side_frame)
            s_lm, s_mask, s_seg = run_pose_and_segmentation(side_frame)
            if s_lm is not None:
                side_data = (side_frame, s_lm, s_mask, s_seg)
                side_failed = False

    measurements, debug_info, warnings, preview = compute_all_measurements(
        front_frame=front_frame,
        front_lm=front_lm,
        front_mask=front_mask,
        front_seg=front_seg,
        user_height_cm=user_height_cm,
        clothing_type=clothing_type,
        side_data=side_data,
        side_failed=side_failed,
    )

    return jsonify({
        "measurements": measurements,
        "debug_info": debug_info,
        "warnings": warnings,
        "preview": preview,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8001)
