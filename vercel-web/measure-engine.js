// Browser-side deterministic body measurement engine using @mediapipe/tasks-vision
// Ports the full silhouette + side-depth + arm-stripping + Ramanujan pipeline from app.py.

// Same MediaPipe version as the Python server (mediapipe==0.10.20) and the same
// pose_landmarker_heavy.task model, so both give the same measurements.
const VISION_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.20";
const WASM_ROOT = `${VISION_CDN}/wasm`;
const POSE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task";
// Small, fast model used only for the live camera guide (not for measuring).
const LIVE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

// MediaPipe Pose 33-landmark indices
const LM = {
  NOSE: 0,
  LEFT_EYE: 2,
  RIGHT_EYE: 5,
  LEFT_EAR: 7,
  RIGHT_EAR: 8,
  MOUTH_LEFT: 9,
  MOUTH_RIGHT: 10,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
  LEFT_KNEE: 25,
  RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,
  RIGHT_ANKLE: 28,
};

const CLOTHING_DEDUCTION_CM = {
  fitted: 0.0,
  regular: 0.8,
  thick: 2.0,
};

const FALLBACK_DEPTH_RATIO = {
  neck: 0.96,
  chest: 0.72,
  waist: 0.76,
  hip: 0.68,
  thigh: 0.98,
};

let visionPromise = null;
let landmarkerPromise = null;
let livePromise = null;

function loadVision() {
  if (!visionPromise) {
    visionPromise = (async () => {
      const mod = await import(`${VISION_CDN}/vision_bundle.mjs`);
      const fileset = await mod.FilesetResolver.forVisionTasks(WASM_ROOT);
      return { PoseLandmarker: mod.PoseLandmarker, fileset };
    })();
    visionPromise.catch(() => (visionPromise = null));
  }
  return visionPromise;
}

const MODEL_CACHE = "bm-models-v1";
const STALL_MS = 45000; // give up if no bytes arrive for this long
const progressListeners = new Set();
let lastProgress = { loaded: 0, total: 0, cached: false, done: false };

/** Subscribe to model download progress: cb({loaded, total, cached, done}). Returns unsubscribe. */
export function onModelProgress(cb) {
  progressListeners.add(cb);
  cb(lastProgress);
  return () => progressListeners.delete(cb);
}
function emitProgress(p) {
  lastProgress = p;
  progressListeners.forEach((cb) => { try { cb(p); } catch { /* ignore */ } });
}

/** Downloads the ~30 MB model with progress, and keeps it in the browser cache for next visits. */
async function downloadModel(url) {
  let cache = null;
  try {
    cache = await caches.open(MODEL_CACHE);
    const hit = await cache.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      emitProgress({ loaded: buf.length, total: buf.length, cached: true, done: true });
      return buf;
    }
  } catch { cache = null; /* Cache API unavailable (private mode etc.) */ }

  const ctrl = new AbortController();
  let stallTimer = setTimeout(() => ctrl.abort(), STALL_MS);
  const bump = () => { clearTimeout(stallTimer); stallTimer = setTimeout(() => ctrl.abort(), STALL_MS); };
  try {
    const res = await fetch(url, { signal: ctrl.signal });
    if (!res.ok) throw new Error(`model HTTP ${res.status}`);
    const total = Number(res.headers.get("content-length")) || 0;
    let buf;
    if (res.body && res.body.getReader) {
      const reader = res.body.getReader();
      const chunks = [];
      let loaded = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.length;
        bump();
        emitProgress({ loaded, total, cached: false, done: false });
      }
      buf = new Uint8Array(loaded);
      let off = 0;
      for (const c of chunks) { buf.set(c, off); off += c.length; }
    } else {
      buf = new Uint8Array(await res.arrayBuffer());
    }
    emitProgress({ loaded: buf.length, total: buf.length, cached: false, done: true });
    if (cache) {
      cache.put(url, new Response(buf, { headers: { "Content-Type": "application/octet-stream" } })).catch(() => {});
    }
    return buf;
  } catch (e) {
    throw new Error(
      e && e.name === "AbortError"
        ? "AI মডেল ডাউনলোড আটকে গেছে। ইন্টারনেট কানেকশন দেখে আবার চেষ্টা করুন।"
        : "AI মডেল ডাউনলোড হয়নি। ইন্টারনেট কানেকশন দেখে আবার চেষ্টা করুন।"
    );
  } finally {
    clearTimeout(stallTimer);
  }
}

export async function initPoseModel() {
  if (landmarkerPromise) return landmarkerPromise;
  landmarkerPromise = (async () => {
    const [{ PoseLandmarker, fileset }, modelBuffer] = await Promise.all([loadVision(), downloadModel(POSE_MODEL_URL)]);
    // CPU delegate on purpose: the Python server also runs this model on CPU (XNNPACK).
    // The GPU path rounds differently and changed results by several cm.
    return PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetBuffer: modelBuffer, delegate: "CPU" },
      runningMode: "IMAGE",
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      outputSegmentationMasks: true,
    });
  })();
  landmarkerPromise.catch(() => (landmarkerPromise = null));
  return landmarkerPromise;
}

/** Fast VIDEO-mode model for the real-time camera guide. */
export async function initLivePoseModel() {
  if (livePromise) return livePromise;
  livePromise = (async () => {
    const { PoseLandmarker, fileset } = await loadVision();
    const opts = (delegate) => ({
      baseOptions: { modelAssetPath: LIVE_MODEL_URL, delegate },
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    try {
      return await PoseLandmarker.createFromOptions(fileset, opts("GPU"));
    } catch {
      return PoseLandmarker.createFromOptions(fileset, opts("CPU"));
    }
  })();
  livePromise.catch(() => (livePromise = null));
  return livePromise;
}

const HEIC_LIB = "https://cdn.jsdelivr.net/npm/heic2any@0.0.4/dist/heic2any.min.js";

function looksHeic(file) {
  return /hei[cf]/i.test(file.type || "") || /\.(heic|heif)$/i.test(file.name || "");
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const el = document.createElement("script");
    el.src = src;
    el.onload = resolve;
    el.onerror = reject;
    document.head.appendChild(el);
  });
}

async function heicToJpeg(file) {
  if (!window.heic2any) await loadScript(HEIC_LIB);
  const out = await window.heic2any({ blob: file, toType: "image/jpeg", quality: 0.92 });
  return Array.isArray(out) ? out[0] : out;
}

// <img> decoding: most tolerant path on phones, and it applies EXIF rotation.
function decodeWithImg(blob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => resolve({ src: img, w: img.naturalWidth, h: img.naturalHeight, done: () => URL.revokeObjectURL(url) });
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("img decode failed")); };
    img.src = url;
  });
}

async function decodeAny(blob) {
  try {
    const bmp = await createImageBitmap(blob, { imageOrientation: "from-image" });
    return { src: bmp, w: bmp.width, h: bmp.height, done: () => bmp.close() };
  } catch (e) {
    console.warn("createImageBitmap failed, trying <img>", e);
  }
  return decodeWithImg(blob);
}

/** Decodes a phone/gallery photo (JPG, PNG, WebP, HEIC, very large photos) into a canvas. */
async function decodeImageToCanvas(file, maxDim = 1600, label = "ছবি") {
  let d = null;
  if (!looksHeic(file)) {
    try { d = await decodeAny(file); } catch (e) { console.warn("decode failed", e); }
  }
  if (!d) {
    // HEIC (iPhone / some Samsung settings) or a format the browser can't read directly
    try { d = await decodeAny(await heicToJpeg(file)); } catch (e) { console.warn("HEIC convert failed", e); }
  }
  if (!d || !d.w || !d.h) {
    throw new Error(`${label}টা পড়া যায়নি। ফোনের ক্যামেরা দিয়ে নতুন করে তুলুন, অথবা JPG/PNG ছবি দিন।`);
  }

  let w = d.w;
  let h = d.h;
  const longest = Math.max(w, h);
  if (longest > maxDim) {
    const s = maxDim / longest;
    w = Math.round(w * s);
    h = Math.round(h * s);
  }
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high"; // closest to cv2.INTER_AREA when shrinking
  ctx.drawImage(d.src, 0, 0, w, h);
  d.done();
  return canvas;
}

function keepLargestComponent(binaryMask, w, h) {
  const total = w * h;
  const labels = new Int32Array(total);
  const queue = new Int32Array(total);
  let bestLabel = 0;
  let bestArea = 0;
  let currentLabel = 0;

  for (let i = 0; i < total; i++) {
    if (binaryMask[i] === 0 || labels[i] !== 0) continue;
    currentLabel++;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    labels[i] = currentLabel;

    // 8-connectivity, same as cv2.connectedComponentsWithStats default in app.py
    while (head < tail) {
      const idx = queue[head++];
      const x = idx % w;
      const y = (idx - x) / w;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if ((dx === 0 && dy === 0) || nx < 0 || nx >= w) continue;
          const n = ny * w + nx;
          if (binaryMask[n] && labels[n] === 0) {
            labels[n] = currentLabel;
            queue[tail++] = n;
          }
        }
      }
    }

    if (tail > bestArea) {
      bestArea = tail;
      bestLabel = currentLabel;
    }
  }

  const out = new Uint8Array(total);
  if (bestLabel > 0) {
    for (let i = 0; i < total; i++) {
      if (labels[i] === bestLabel) out[i] = 1;
    }
  }
  return out;
}

// cv2.getStructuringElement(MORPH_ELLIPSE, (3,3)) is a 3x3 cross. OpenCV pads
// dilation with 0 and erosion with 1 at the borders (its default border value).
function morphCloseCross(mask, w, h) {
  const dil = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      dil[i] =
        mask[i] ||
        (x > 0 && mask[i - 1]) ||
        (x < w - 1 && mask[i + 1]) ||
        (y > 0 && mask[i - w]) ||
        (y < h - 1 && mask[i + w])
          ? 1
          : 0;
    }
  }
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      out[i] =
        dil[i] &&
        (x === 0 || dil[i - 1]) &&
        (x === w - 1 || dil[i + 1]) &&
        (y === 0 || dil[i - w]) &&
        (y === h - 1 || dil[i + w])
          ? 1
          : 0;
    }
  }
  return out;
}

async function runPoseAndSegmentation(landmarker, canvas) {
  const result = landmarker.detect(canvas);
  if (!result.landmarks?.length || !result.segmentationMasks?.length) {
    if (result.segmentationMasks) {
      for (const m of result.segmentationMasks) m.close();
    }
    return null;
  }

  const landmarks = result.landmarks[0];
  const maskObj = result.segmentationMasks[0];
  const mw = maskObj.width;
  const mh = maskObj.height;
  const rawFloat = maskObj.getAsFloat32Array();
  const seg = new Float32Array(rawFloat); // copy before closing WASM memory
  for (const m of result.segmentationMasks) m.close();

  const bin = new Uint8Array(mw * mh);
  for (let i = 0; i < seg.length; i++) {
    bin[i] = seg[i] > 0.5 ? 1 : 0;
  }
  const mask = morphCloseCross(keepLargestComponent(bin, mw, mh), mw, mh);

  return { landmarks, mask, seg, w: mw, h: mh, canvas };
}

function lmPt(landmarks, idx, w, h) {
  const p = landmarks[idx];
  return {
    x: p.x * w,
    y: p.y * h,
    vis: p.visibility ?? 1.0,
    raw: p,
  };
}

function isInFrame(pRaw, minVis = 0.45, margin = 0.015) {
  const vis = pRaw.visibility ?? 1.0;
  return vis >= minVis && pRaw.x >= -margin && pRaw.x <= 1 + margin && pRaw.y >= -margin && pRaw.y <= 1 - margin;
}

function clip(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function validateFrontLandmarks(landmarks, w, h) {
  const req = [LM.NOSE, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_ELBOW, LM.RIGHT_ELBOW, LM.LEFT_HIP, LM.RIGHT_HIP];
  for (const idx of req) {
    const p = landmarks[idx];
    const vis = p.visibility ?? 1.0;
    if (vis < 0.45 || p.x < -0.05 || p.x > 1.05 || p.y < -0.05 || p.y > 1.05) {
      return "পুরো শরীর ফ্রেমে আসেনি। মাথা থেকে পা পর্যন্ত যেন দেখা যায়, এমনভাবে ছবি তুলুন।";
    }
  }
  const nose = lmPt(landmarks, LM.NOSE, w, h);
  const ls = lmPt(landmarks, LM.LEFT_SHOULDER, w, h);
  const rs = lmPt(landmarks, LM.RIGHT_SHOULDER, w, h);
  const shoulderW = Math.abs(ls.x - rs.x);
  const headToSh = Math.abs((ls.y + rs.y) / 2 - nose.y);
  if (shoulderW < headToSh * 0.9) {
    return "ক্যামেরা থেকে আরেকটু দূরে দাঁড়ান। শুধু মুখ না, পুরো শরীর দেখা যেতে হবে।";
  }
  return null;
}

function estimateScaleCmPerPx(landmarks, mask, w, h, heightCm) {
  const warnings = [];
  const nose = lmPt(landmarks, LM.NOSE, w, h);
  const le = lmPt(landmarks, LM.LEFT_EYE, w, h);
  const re = lmPt(landmarks, LM.RIGHT_EYE, w, h);
  const lh = lmPt(landmarks, LM.LEFT_HIP, w, h);
  const rh = lmPt(landmarks, LM.RIGHT_HIP, w, h);
  const lk = lmPt(landmarks, LM.LEFT_KNEE, w, h);
  const rk = lmPt(landmarks, LM.RIGHT_KNEE, w, h);
  const la = lmPt(landmarks, LM.LEFT_ANKLE, w, h);
  const ra = lmPt(landmarks, LM.RIGHT_ANKLE, w, h);

  const eyeY = (le.y + re.y) / 2;
  const bandHalf = Math.max(30, Math.trunc(w * 0.14)); // int() in app.py truncates
  const x0 = Math.max(0, Math.round(nose.x) - bandHalf);
  const x1 = Math.min(w, Math.round(nose.x) + bandHalf); // exclusive, like mask[:, x0:x1]
  let topY = null;
  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = x0; x < x1; x++) {
      if (mask[rowOff + x]) {
        topY = y;
        break;
      }
    }
    if (topY !== null) break;
  }
  if (topY === null) topY = Math.max(0, eyeY - 0.064 * h);

  const headClipped = topY <= 2;
  if (headClipped) {
    warnings.push("ছবির উপরে মাথা কিছুটা কেটে গেছে—সম্পূর্ণ মাথা ফ্রেমে রাখলে মাপ আরও নিখুঁত হবে।");
  }

  const ankles = [];
  if (isInFrame(la.raw)) ankles.push(la.y);
  if (isInFrame(ra.raw)) ankles.push(ra.y);

  if (ankles.length) {
    const ankleY = ankles.reduce((a, b) => a + b, 0) / ankles.length;
    const estEye = (ankleY - eyeY) / 0.892;
    let personHPx = estEye;
    if (!headClipped) {
      const estTop = (ankleY - topY) / 0.956;
      if (Math.abs(estTop - estEye) / Math.max(estEye, 1) > 0.06) {
        personHPx = 0.75 * estEye + 0.25 * estTop;
      } else {
        personHPx = 0.5 * (estEye + estTop);
      }
    }
    return { cmPerPx: heightCm / personHPx, tier: "full_body", warnings };
  }

  const knees = [];
  if (isInFrame(lk.raw)) knees.push(lk.y);
  if (isInFrame(rk.raw)) knees.push(rk.y);

  if (knees.length) {
    const kneeY = knees.reduce((a, b) => a + b, 0) / knees.length;
    const estEye = (kneeY - eyeY) / 0.68;
    const personHPx = headClipped ? estEye : 0.5 * (estEye + (kneeY - topY) / 0.745);
    warnings.push(
      "ছবিতে পা/গোড়ালি কেটে গেছে—মাপ আনুমানিক স্কেল থেকে হিসাব করা হয়েছে। নিখুঁত দর্জি মাপের জন্য মাথা থেকে পা পর্যন্ত পুরো শরীরের ছবি দিন।"
    );
    return { cmPerPx: heightCm / personHPx, tier: "knees_only", warnings };
  }

  const hipY = (lh.y + rh.y) / 2;
  const estEye = (hipY - eyeY) / 0.45;
  const personHPx = headClipped ? estEye : 0.5 * (estEye + (hipY - topY) / 0.515);
  warnings.push(
    "ছবিতে কোমরের নিচের অংশ নেই—উচ্চতা স্কেলিং অনেকটা আনুমানিক হয়েছে। সঠিক মাপের জন্য অবশ্যই মাথা থেকে পা পর্যন্ত পুরো ছবি দিন।"
  );
  return { cmPerPx: heightCm / Math.max(personHPx, 1), tier: "upper_only", warnings };
}

function subpixelRunAtY(mask, seg, w, h, y, cx, searchRadius = 45) {
  const yi = clip(Math.round(y), 0, h - 1);
  let ci = clip(Math.round(cx), 0, w - 1);
  const off = yi * w;

  if (!mask[off + ci]) {
    let bestX = -1;
    let bestDist = searchRadius + 1;
    const lo = Math.max(0, ci - searchRadius);
    const hi = Math.min(w - 1, ci + searchRadius);
    for (let x = lo; x <= hi; x++) {
      if (mask[off + x]) {
        const d = Math.abs(x - ci);
        if (d < bestDist) {
          bestDist = d;
          bestX = x;
        }
      }
    }
    if (bestX < 0) return null;
    ci = bestX;
  }

  let l = ci;
  while (l > 0 && mask[off + l - 1]) l--;
  let r = ci;
  while (r < w - 1 && mask[off + r + 1]) r++;

  let lf = l;
  if (l > 0) {
    const v0 = seg[off + l - 1];
    const v1 = seg[off + l];
    if (v1 > v0) lf = l - 1 + clip((0.5 - v0) / (v1 - v0), 0, 1);
  }
  let rf = r;
  if (r < w - 1) {
    const v0 = seg[off + r];
    const v1 = seg[off + r + 1];
    if (v0 > v1) rf = r + clip((v0 - 0.5) / (v0 - v1), 0, 1);
  }
  return [lf, rf];
}

function armXAtY(a, b, c, y) {
  for (const [p1, p2] of [
    [a, b],
    [b, c],
  ]) {
    const yMin = Math.min(p1.y, p2.y);
    const yMax = Math.max(p1.y, p2.y);
    if (y >= yMin && y <= yMax && Math.abs(p2.y - p1.y) > 1e-3) {
      const t = (y - p1.y) / (p2.y - p1.y);
      return p1.x + t * (p2.x - p1.x);
    }
  }
  return null;
}

function frontTorsoSpan(mask, seg, landmarks, w, h, y, pxPerCm) {
  const ls = lmPt(landmarks, LM.LEFT_SHOULDER, w, h);
  const rs = lmPt(landmarks, LM.RIGHT_SHOULDER, w, h);
  const le = lmPt(landmarks, LM.LEFT_ELBOW, w, h);
  const re = lmPt(landmarks, LM.RIGHT_ELBOW, w, h);
  const lw = lmPt(landmarks, LM.LEFT_WRIST, w, h);
  const rw = lmPt(landmarks, LM.RIGHT_WRIST, w, h);
  const lh = lmPt(landmarks, LM.LEFT_HIP, w, h);
  const rh = lmPt(landmarks, LM.RIGHT_HIP, w, h);

  const shY = (ls.y + rs.y) / 2;
  const hpY = (lh.y + rh.y) / 2;
  const t = clip((y - shY) / Math.max(hpY - shY, 1), 0, 1);
  const cx = (1 - t) * ((ls.x + rs.x) / 2) + t * ((lh.x + rh.x) / 2);

  const span = subpixelRunAtY(mask, seg, w, h, y, cx);
  if (!span) return null;
  let [lf, rf] = span;

  const arm1 = armXAtY(ls, le, lw, y);
  const arm2 = armXAtY(rs, re, rw, y);
  const isUpper = y < (le.y + re.y) / 2;
  const minR = (isUpper ? 3.2 : 2.4) * pxPerCm;
  const maxR = (isUpper ? 7.2 : 5.2) * pxPerCm;

  for (const ax of [arm1, arm2]) {
    if (ax === null) continue;
    if (ax > cx && rf > ax) {
      rf = Math.min(rf, ax - clip(rf - ax, minR, maxR));
    } else if (ax < cx && lf < ax) {
      lf = Math.max(lf, ax + clip(ax - lf, minR, maxR));
    }
  }
  return rf > lf ? [lf, rf, rf - lf] : null;
}

function medianFrontTorsoSpan(mask, seg, landmarks, w, h, yCenter, bandPx, pxPerCm) {
  const spans = [];
  for (let i = 0; i < 7; i++) {
    const y = yCenter - bandPx + (2 * bandPx * i) / 6;
    const s = frontTorsoSpan(mask, seg, landmarks, w, h, y, pxPerCm);
    if (s) spans.push(s);
  }
  if (!spans.length) return null;
  spans.sort((a, b) => a[2] - b[2]);
  return spans[Math.floor(spans.length / 2)];
}

function analyzeSideDepths(sideRes, cmPerPx) {
  const { landmarks, mask, seg, w, h } = sideRes;
  const pxPerCm = 1 / cmPerPx;
  const warnings = [];
  const overlayLines = [];

  const nose = lmPt(landmarks, LM.NOSE, w, h);
  const lear = lmPt(landmarks, LM.LEFT_EAR, w, h);
  const rear = lmPt(landmarks, LM.RIGHT_EAR, w, h);
  const ml = lmPt(landmarks, LM.MOUTH_LEFT, w, h);
  const mr = lmPt(landmarks, LM.MOUTH_RIGHT, w, h);
  const ls = lmPt(landmarks, LM.LEFT_SHOULDER, w, h);
  const rs = lmPt(landmarks, LM.RIGHT_SHOULDER, w, h);
  const le = lmPt(landmarks, LM.LEFT_ELBOW, w, h);
  const re = lmPt(landmarks, LM.RIGHT_ELBOW, w, h);
  const lw = lmPt(landmarks, LM.LEFT_WRIST, w, h);
  const rw = lmPt(landmarks, LM.RIGHT_WRIST, w, h);
  const lh = lmPt(landmarks, LM.LEFT_HIP, w, h);
  const rh = lmPt(landmarks, LM.RIGHT_HIP, w, h);
  const lk = lmPt(landmarks, LM.LEFT_KNEE, w, h);
  const rk = lmPt(landmarks, LM.RIGHT_KNEE, w, h);

  const shY = (ls.y + rs.y) / 2;
  const hpY = (lh.y + rh.y) / 2;
  const torsoH = Math.max(hpY - shY, 1);
  const shX = (ls.x + rs.x) / 2;
  const hpX = (lh.x + rh.x) / 2;

  const earX = (lear.x + rear.x) / 2;
  const facing = nose.x >= earX ? 1 : -1;
  const visWr = re.vis + rw.vis >= le.vis + lw.vis ? rw : lw;

  const sideSpan = (y) => {
    const t = clip((y - shY) / torsoH, 0, 1);
    const cx = (1 - t) * shX + t * hpX;
    return subpixelRunAtY(mask, seg, w, h, y, cx, 60);
  };

  const medianSideSpan = (yCenter, bandPx) => {
    const spans = [];
    for (let i = 0; i < 7; i++) {
      const y = yCenter - bandPx + (2 * bandPx * i) / 6;
      const s = sideSpan(y);
      if (s) spans.push([s[0], s[1], s[1] - s[0]]);
    }
    if (!spans.length) return null;
    spans.sort((a, b) => a[2] - b[2]);
    return spans[Math.floor(spans.length / 2)];
  };

  const depths = {};
  const band = Math.max(4, torsoH * 0.025);

  const mouthY = (ml.y + mr.y) / 2;
  const neckCandidates = [];
  for (let i = 0; i < 11; i++) {
    const ny = mouthY + (0.22 + (0.43 * i) / 10) * (shY - mouthY);
    const s = sideSpan(ny);
    if (s) neckCandidates.push([ny, s[0], s[1], s[1] - s[0]]);
  }
  if (neckCandidates.length) {
    neckCandidates.sort((a, b) => a[3] - b[3]);
    const best = neckCandidates[0];
    depths.neck = best[3] * cmPerPx;
    overlayLines.push(["Neck", best[0], best[1], best[2], "#ffc800"]);
  }

  const chestY = shY + 0.22 * torsoH;
  const ch = medianSideSpan(chestY, band);
  if (ch) {
    depths.chest = ch[2] * cmPerPx;
    overlayLines.push(["Chest", chestY, ch[0], ch[1], "#00d278"]);
  }

  const hipY = shY + 1.02 * torsoH;
  const hp = medianSideSpan(hipY, band);
  if (hp) {
    depths.hip = hp[2] * cmPerPx;
    overlayLines.push(["Hip", hipY, hp[0], hp[1], "#ff6e50"]);
  }

  const waistY = shY + 0.62 * torsoH;
  const wa = medianSideSpan(waistY, band);
  const wristForwardCm = (visWr.x - hpX) * facing * cmPerPx;
  let armOccludes = false;
  if (wa && wristForwardCm > 6.0 && ch && hp) {
    if (facing > 0) {
      const expFront = 0.5 * (ch[1] + hp[1]);
      if (wa[1] > expFront + 2.5 * pxPerCm) {
        armOccludes = true;
        wa[1] = expFront;
        wa[2] = Math.max(1, wa[1] - wa[0]);
      }
    } else {
      const expFront = 0.5 * (ch[0] + hp[0]);
      if (wa[0] < expFront - 2.5 * pxPerCm) {
        armOccludes = true;
        wa[0] = expFront;
        wa[2] = Math.max(1, wa[1] - wa[0]);
      }
    }
  }
  if (armOccludes) {
    warnings.push(
      "পাশের ছবিতে হাত সামনের দিকে থাকায় কোমরের পাশের মাপ কিছুটা ঢেকে গিয়েছিল (স্বয়ংক্রিয়ভাবে সংশোধন করা হয়েছে)। সবচেয়ে নিখুঁত কোমরের মাপের জন্য পাশের ছবিতে হাত সোজা পাশে বা বুকের ওপর হালকা ভাঁজ করে রাখুন।"
    );
  }
  if (wa) {
    depths.waist = wa[2] * cmPerPx;
    overlayLines.push(["Waist", waistY, wa[0], wa[1], "#00b4ff"]);
  }

  if (isInFrame(lk.raw) || isInFrame(rk.raw)) {
    const knY = rk.vis >= lk.vis ? rk.y : lk.y;
    const knX = rk.vis >= lk.vis ? rk.x : lk.x;
    const thighY = hpY + 0.25 * (knY - hpY);
    const thighCx = hpX + 0.25 * (knX - hpX);
    const th = subpixelRunAtY(mask, seg, w, h, thighY, thighCx, 60);
    if (th) {
      depths.thigh = (th[1] - th[0]) * cmPerPx;
      overlayLines.push(["Thigh", thighY, th[0], th[1], "#c878ff"]);
    }
  }

  return { depths, overlayLines, warnings };
}

function ramanujan(widthCm, depthCm) {
  const a = Math.max(widthCm, 0.1) / 2;
  const b = Math.max(depthCm, 0.1) / 2;
  const h = ((a - b) / (a + b)) ** 2;
  return Math.PI * (a + b) * (1 + (3 * h) / (10 + Math.sqrt(Math.max(0, 4 - 3 * h))));
}

function round1(v) {
  return Math.round(v * 10) / 10;
}

function renderOverlayDataUrl(canvas, mask, mw, mh, lines, segments = [], maxWidth = 520) {
  const w = canvas.width;
  const h = canvas.height;
  const outW = w > maxWidth ? maxWidth : w;
  const scale = outW / w;
  const outH = Math.round(h * scale);

  const out = document.createElement("canvas");
  out.width = outW;
  out.height = outH;
  const ctx = out.getContext("2d");
  ctx.drawImage(canvas, 0, 0, outW, outH);

  // Draw crisp green silhouette outline
  const sx = outW / mw;
  const sy = outH / mh;
  const imgData = ctx.getImageData(0, 0, outW, outH);
  const px = imgData.data;
  for (let oy = 1; oy < outH - 1; oy++) {
    const my = Math.min(mh - 2, Math.max(1, Math.round(oy / sy)));
    for (let ox = 1; ox < outW - 1; ox++) {
      const mx = Math.min(mw - 2, Math.max(1, Math.round(ox / sx)));
      const idx = my * mw + mx;
      if (mask[idx]) {
        if (!mask[idx - 1] || !mask[idx + 1] || !mask[idx - mw] || !mask[idx + mw]) {
          const p = (oy * outW + ox) * 4;
          px[p] = 60;
          px[p + 1] = 220;
          px[p + 2] = 140;
          px[p + 3] = 255;
        }
      }
    }
  }
  ctx.putImageData(imgData, 0, 0);

  const mxScale = outW / mw;
  const myScale = outH / mh;
  ctx.lineWidth = Math.max(2, Math.round(outW / 180));
  ctx.font = `600 ${Math.max(11, Math.round(outW / 38))}px system-ui, sans-serif`;

  for (const [p1, p2, color] of segments) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(p1.x * mxScale, p1.y * myScale);
    ctx.lineTo(p2.x * mxScale, p2.y * myScale);
    ctx.stroke();
  }

  for (const [label, y, x1, x2, color] of lines) {
    const syPos = y * myScale;
    const sx1 = x1 * mxScale;
    const sx2 = x2 * mxScale;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(sx1, syPos);
    ctx.lineTo(sx2, syPos);
    ctx.stroke();

    for (const pxPos of [sx1, sx2]) {
      ctx.beginPath();
      ctx.arc(pxPos, syPos, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }

    const tw = ctx.measureText(label).width;
    const tx = clip((sx1 + sx2) / 2 - tw / 2, 6, outW - tw - 10);
    const ty = Math.max(18, syPos - 7);
    ctx.fillStyle = "rgba(20, 24, 28, 0.85)";
    ctx.fillRect(tx - 4, ty - 13, tw + 8, 17);
    ctx.fillStyle = color;
    ctx.fillText(label, tx, ty);
  }

  return out.toDataURL("image/jpeg", 0.82);
}

const nextPaint = () => new Promise((r) => setTimeout(r, 40));

export async function measureInBrowser(frontFile, sideFile, heightCm, clothingType = "fitted", onStage = () => {}) {
  const landmarker = await initPoseModel();
  onStage("front");
  await nextPaint();

  const frontCanvas = await decodeImageToCanvas(frontFile, 1600, "সামনের ছবি");
  const frontRes = await runPoseAndSegmentation(landmarker, frontCanvas);
  if (!frontRes) {
    throw new Error("ছবিতে কোনো মানুষ পাওয়া যায়নি। ফ্রেমে পরিষ্কারভাবে দাঁড়িয়ে আবার ছবি তুলুন।");
  }

  const invalidMsg = validateFrontLandmarks(frontRes.landmarks, frontRes.w, frontRes.h);
  if (invalidMsg) {
    throw new Error(invalidMsg);
  }

  const { landmarks: flm, mask: fMask, seg: fSeg, w: fw, h: fh } = frontRes;
  const { cmPerPx: fCmPerPx, tier: frontTier, warnings } = estimateScaleCmPerPx(flm, fMask, fw, fh, heightCm);
  const fPxPerCm = 1 / fCmPerPx;
  const deductCm = CLOTHING_DEDUCTION_CM[clothingType] ?? 0;
  const applyClothing = (v, factor = 1) => Math.max(5, v - deductCm * factor);

  const ml = lmPt(flm, LM.MOUTH_LEFT, fw, fh);
  const mr = lmPt(flm, LM.MOUTH_RIGHT, fw, fh);
  const ls = lmPt(flm, LM.LEFT_SHOULDER, fw, fh);
  const rs = lmPt(flm, LM.RIGHT_SHOULDER, fw, fh);
  const le = lmPt(flm, LM.LEFT_ELBOW, fw, fh);
  const re = lmPt(flm, LM.RIGHT_ELBOW, fw, fh);
  const lw = lmPt(flm, LM.LEFT_WRIST, fw, fh);
  const rw = lmPt(flm, LM.RIGHT_WRIST, fw, fh);
  const lh = lmPt(flm, LM.LEFT_HIP, fw, fh);
  const rh = lmPt(flm, LM.RIGHT_HIP, fw, fh);
  const lk = lmPt(flm, LM.LEFT_KNEE, fw, fh);
  const rk = lmPt(flm, LM.RIGHT_KNEE, fw, fh);
  const la = lmPt(flm, LM.LEFT_ANKLE, fw, fh);
  const ra = lmPt(flm, LM.RIGHT_ANKLE, fw, fh);

  const shY = (ls.y + rs.y) / 2;
  const hpY = (lh.y + rh.y) / 2;
  const torsoH = Math.max(hpY - shY, 1);
  const shCx = (ls.x + rs.x) / 2;
  const band = Math.max(4, torsoH * 0.025);

  let shAngle = Math.abs((Math.atan2(ls.y - rs.y, ls.x - rs.x) * 180) / Math.PI);
  if (shAngle > 90) shAngle = 180 - shAngle;
  if (shAngle > 6) {
    warnings.push("ছবিতে ক্যামেরা বা কাঁধ কিছুটা বাঁকা—সোজা হয়ে দাঁড়ালে এবং ফোন সোজা রাখলে মাপ আরও নিখুঁত হবে।");
  }

  let sideDepths = {};
  let sideOverlay = null;
  let sideUsed = false;
  let sideScaleCmPerPx = null;

  if (sideFile) {
    onStage("side");
    await nextPaint();
    // Same as app.py: an unreadable side photo is not fatal, we fall back to front-only.
    let sideCanvas = null;
    try {
      sideCanvas = await decodeImageToCanvas(sideFile, 1600, "পাশের ছবি");
    } catch (e) {
      console.warn(e);
    }
    const sideRes = sideCanvas ? await runPoseAndSegmentation(landmarker, sideCanvas) : null;
    if (sideRes) {
      const sScale = estimateScaleCmPerPx(sideRes.landmarks, sideRes.mask, sideRes.w, sideRes.h, heightCm);
      sideScaleCmPerPx = sScale.cmPerPx;
      const sAnalysis = analyzeSideDepths(sideRes, sScale.cmPerPx);
      sideDepths = sAnalysis.depths;
      sideUsed = Object.keys(sideDepths).length > 0;
      warnings.push(...sAnalysis.warnings);
      if (!warnings.length && sScale.warnings.length) warnings.push(...sScale.warnings);
      sideOverlay = renderOverlayDataUrl(sideCanvas, sideRes.mask, sideRes.w, sideRes.h, sAnalysis.overlayLines);
    } else {
      warnings.push("পাশের ছবিতে শরীর পরিষ্কার শনাক্ত হয়নি—শুধু সামনের ছবি থেকে হিসাব করা হয়েছে।");
    }
  } else {
    warnings.push("পাশের ছবি দেওয়া হয়নি—বুকের/কোমরের/হিপের ঘের অনুপাত থেকে অনুমান করা হয়েছে। নিখুঁত ঘেরের মাপের জন্য পাশের ছবিও দিন।");
  }

  const measurements = {};
  const frontLines = [];
  const frontSegments = [];

  // 1. Neck
  const mouthY = (ml.y + mr.y) / 2;
  const neckCandidates = [];
  for (let i = 0; i < 11; i++) {
    const ny = mouthY + (0.22 + (0.43 * i) / 10) * (shY - mouthY);
    const s = subpixelRunAtY(fMask, fSeg, fw, fh, ny, shCx, 50);
    if (s) neckCandidates.push([ny, s[0], s[1], s[1] - s[0]]);
  }
  let neckW;
  if (neckCandidates.length) {
    neckCandidates.sort((a, b) => a[3] - b[3]);
    const best = neckCandidates[0];
    neckW = applyClothing(best[3] * fCmPerPx, 0.25);
    frontLines.push(["Neck", best[0], best[1], best[2], "#ffc800"]);
  } else {
    neckW = Math.abs(ls.x - rs.x) * fCmPerPx * 0.34;
  }
  const neckD =
    sideDepths.neck != null
      ? clip(applyClothing(sideDepths.neck, 0.25), neckW * 0.85, neckW * 1.12)
      : neckW * FALLBACK_DEPTH_RATIO.neck;
  measurements.neck_width = round1(neckW);
  measurements.neck = round1(ramanujan(neckW, neckD));

  // 2. Shoulder
  const shLmDist = dist(ls, rs) * fCmPerPx;
  const shTopY = shY - 0.04 * torsoH;
  const shSpan = subpixelRunAtY(fMask, fSeg, fw, fh, shTopY, shCx, 80);
  if (shSpan) {
    const silSh = applyClothing((shSpan[1] - shSpan[0]) * fCmPerPx, 0.8);
    measurements.shoulder_width = round1(clip(silSh, shLmDist * 1.14, shLmDist * 1.32));
    frontLines.push(["Shoulder", shTopY, shSpan[0], shSpan[1], "#ffa500"]);
  } else {
    measurements.shoulder_width = round1(shLmDist * 1.22);
  }

  // 3. Chest
  const chestY = shY + 0.28 * torsoH;
  const chSpan = medianFrontTorsoSpan(fMask, fSeg, flm, fw, fh, chestY, band, fPxPerCm);
  const chestW = chSpan ? applyClothing(chSpan[2] * fCmPerPx, 1) : shLmDist * 0.92;
  if (chSpan) frontLines.push(["Chest", chestY, chSpan[0], chSpan[1], "#00d278"]);
  const chestD =
    sideDepths.chest != null
      ? clip(applyClothing(sideDepths.chest, 1), chestW * 0.5, chestW * 1.05)
      : chestW * FALLBACK_DEPTH_RATIO.chest;
  measurements.chest_width = round1(chestW);
  measurements.chest_circumference = round1(ramanujan(chestW, chestD) * 1.02);

  // 4. Waist
  const waistY = shY + 0.62 * torsoH;
  const waSpan = medianFrontTorsoSpan(fMask, fSeg, flm, fw, fh, waistY, band, fPxPerCm);
  const waistW = waSpan ? applyClothing(waSpan[2] * fCmPerPx, 1) : dist(lh, rh) * fCmPerPx * 1.35;
  if (waSpan) frontLines.push(["Waist", waistY, waSpan[0], waSpan[1], "#00b4ff"]);
  const waistD =
    sideDepths.waist != null
      ? clip(applyClothing(sideDepths.waist, 1), waistW * 0.5, waistW * 1.15)
      : waistW * FALLBACK_DEPTH_RATIO.waist;
  measurements.waist_width = round1(waistW);
  measurements.waist = round1(ramanujan(waistW, waistD));

  // 5. Hip
  const hipY = shY + 1.02 * torsoH;
  const hpSpan = medianFrontTorsoSpan(fMask, fSeg, flm, fw, fh, hipY, band, fPxPerCm);
  const hipW = hpSpan ? applyClothing(hpSpan[2] * fCmPerPx, 1) : dist(lh, rh) * fCmPerPx * 1.55;
  if (hpSpan) frontLines.push(["Hip", hipY, hpSpan[0], hpSpan[1], "#ff6e50"]);
  const hipD =
    sideDepths.hip != null
      ? clip(applyClothing(sideDepths.hip, 1), hipW * 0.48, hipW * 1.0)
      : hipW * FALLBACK_DEPTH_RATIO.hip;
  measurements.hip_width = round1(hipW);
  measurements.hip = round1(ramanujan(hipW, hipD) * 1.02);

  // 6. Arm length
  const armLens = [];
  if (lw.vis >= 0.45) {
    armLens.push((dist(ls, le) + dist(le, lw)) * fCmPerPx);
    frontSegments.push([ls, le, "#f0f05a"], [le, lw, "#f0f05a"]);
  }
  if (rw.vis >= 0.45) {
    armLens.push((dist(rs, re) + dist(re, rw)) * fCmPerPx);
    frontSegments.push([rs, re, "#f0f05a"], [re, rw, "#f0f05a"]);
  }
  if (armLens.length) {
    const avgArm = armLens.reduce((a, b) => a + b, 0) / armLens.length;
    measurements.arm_length = round1(avgArm + 0.11 * shLmDist);
  }

  // 7. Shirt length
  const hpsY = shY - 0.08 * torsoH;
  const shirtHemY = hpY + 0.2 * torsoH;
  measurements.shirt_length = round1((shirtHemY - hpsY) * fCmPerPx);

  // 8. Thigh
  if (isInFrame(lk.raw) && isInFrame(rk.raw)) {
    const knY = (lk.y + rk.y) / 2;
    const thighY = hpY + 0.28 * (knY - hpY);
    const lCx = lh.x + 0.28 * (lk.x - lh.x);
    const rCx = rh.x + 0.28 * (rk.x - rh.x);
    const lSpan = subpixelRunAtY(fMask, fSeg, fw, fh, thighY, lCx, 40);
    const rSpan = subpixelRunAtY(fMask, fSeg, fw, fh, thighY, rCx, 40);
    let thighW = null;
    if (lSpan && rSpan) {
      if (Math.abs(lSpan[0] - rSpan[0]) < 2 && Math.abs(lSpan[1] - rSpan[1]) < 2) {
        thighW = applyClothing(((lSpan[1] - lSpan[0]) / 2) * fCmPerPx, 0.6);
        frontLines.push(["Thigh", thighY, lSpan[0], (lSpan[0] + lSpan[1]) / 2, "#c878ff"]);
      } else {
        thighW = applyClothing((((lSpan[1] - lSpan[0]) + (rSpan[1] - rSpan[0])) / 2) * fCmPerPx, 0.6);
        frontLines.push(["Thigh", thighY, lSpan[0], lSpan[1], "#c878ff"]);
      }
    }
    if (thighW !== null) {
      const thighD =
        sideDepths.thigh != null
          ? clip(applyClothing(sideDepths.thigh, 0.6), thighW * 0.85, thighW * 1.08)
          : thighW * FALLBACK_DEPTH_RATIO.thigh;
      measurements.thigh = round1(thighW);
      measurements.thigh_circumference = round1(ramanujan(thighW, thighD));
    }
  }

  // 9. Trouser length
  const anklesY = [];
  if (isInFrame(la.raw)) anklesY.push(la.y);
  if (isInFrame(ra.raw)) anklesY.push(ra.y);
  if (anklesY.length) {
    const ankleY = anklesY.reduce((a, b) => a + b, 0) / anklesY.length;
    measurements.trouser_length = round1((ankleY - waistY) * fCmPerPx);
  }

  const frontOverlay = renderOverlayDataUrl(frontCanvas, fMask, fw, fh, frontLines, frontSegments);
  const confidence = frontTier === "full_body" && sideUsed && shAngle <= 6 ? "high" : frontTier === "full_body" ? "medium" : "low";

  return {
    measurements,
    debug_info: {
      scale_factor: Number(fCmPerPx.toFixed(5)),
      side_scale_factor: sideScaleCmPerPx ? Number(sideScaleCmPerPx.toFixed(5)) : null,
      user_height_cm: Number(heightCm),
      clothing_type: clothingType,
      side_photo_used: sideUsed,
      calibration_tier: frontTier,
      confidence,
      runtime: "browser",
    },
    warnings,
    preview: {
      front: frontOverlay,
      side: sideOverlay,
    },
  };
}
