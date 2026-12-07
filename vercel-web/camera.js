// Live camera capture with real-time pose guidance.
// Shows the user, in plain Bangla, what to fix (distance, full body, pose, phone tilt)
// and auto-captures with a 3-2-1 countdown once everything is right.
import { initLivePoseModel } from "./measure-engine.js";

const L = { NOSE: 0, L_EYE: 2, R_EYE: 5, L_SH: 11, R_SH: 12, L_EL: 13, R_EL: 14, L_WR: 15, R_WR: 16, L_HIP: 23, R_HIP: 24, L_KN: 25, R_KN: 26, L_AN: 27, R_AN: 28 };
const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28]];

export function cameraSupported() {
  return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia) && window.isSecureContext;
}

const vis = (p) => (p && (p.visibility ?? 1)) || 0;

/** Returns [{ok, text}] checks for the current pose. */
function evaluatePose(lm, pose, tilt) {
  if (!lm) return { checks: [{ ok: false, text: "ফ্রেমে কাউকে দেখা যাচ্ছে না — ক্যামেরার সামনে দাঁড়ান" }], allOk: false };
  const checks = [];
  const eyeY = Math.min(lm[L.L_EYE].y, lm[L.R_EYE].y);
  const headTop = eyeY - 0.06; // approx. top of head
  const ankVisible = vis(lm[L.L_AN]) > 0.5 || vis(lm[L.R_AN]) > 0.5;
  const ankleY = Math.max(lm[L.L_AN].y, lm[L.R_AN].y);
  const footBottom = ankleY + 0.03;

  const headIn = headTop > 0.01;
  const feetIn = ankVisible && footBottom < 0.99;
  const span = ankleY - eyeY;

  if (!headIn && !feetIn) checks.push({ ok: false, text: "পিছিয়ে যান — মাথা ও পা দুটোই ফ্রেমের বাইরে" });
  else if (!headIn) checks.push({ ok: false, text: "মাথা কেটে যাচ্ছে — পিছিয়ে যান বা ফোন একটু নিচু করুন" });
  else if (!feetIn) checks.push({ ok: false, text: "পা দেখা যাচ্ছে না — পিছিয়ে যান বা ফোন একটু উঁচু করুন" });
  else if (span < 0.55) checks.push({ ok: false, text: "আরেকটু কাছে আসুন — শরীর ফ্রেমে খুব ছোট" });
  else checks.push({ ok: true, text: "মাথা থেকে পা পুরোটা ফ্রেমে আছে" });

  const cx = (lm[L.L_HIP].x + lm[L.R_HIP].x + lm[L.L_SH].x + lm[L.R_SH].x) / 4;
  if (cx < 0.3) checks.push({ ok: false, text: "ফ্রেমের মাঝখানে আসুন (একটু অন্য পাশে সরুন)" });
  else if (cx > 0.7) checks.push({ ok: false, text: "ফ্রেমের মাঝখানে আসুন (একটু অন্য পাশে সরুন)" });
  else checks.push({ ok: true, text: "মাঝখানে আছেন" });

  const shW = Math.abs(lm[L.L_SH].x - lm[L.R_SH].x);
  const torso = Math.abs((lm[L.L_HIP].y + lm[L.R_HIP].y) / 2 - (lm[L.L_SH].y + lm[L.R_SH].y) / 2) || 1e-3;
  const ratio = shW / torso;

  if (pose === "front") {
    if (ratio < 0.45) checks.push({ ok: false, text: "ক্যামেরার দিকে সোজা মুখ করে দাঁড়ান" });
    else checks.push({ ok: true, text: "সামনে মুখ করে আছেন" });
    const mid = (lm[L.L_SH].x + lm[L.R_SH].x) / 2;
    const armOut = (wr, hip) => Math.abs(lm[wr].x - mid) > Math.abs(lm[hip].x - mid) + 0.025;
    const armsOk = armOut(L.L_WR, L.L_HIP) && armOut(L.R_WR, L.R_HIP);
    checks.push(armsOk
      ? { ok: true, text: "হাত শরীর থেকে আলাদা আছে" }
      : { ok: false, text: "দুই হাত শরীর থেকে একটু দূরে রাখুন (A-আকারে)" });
  } else {
    if (ratio > 0.3) checks.push({ ok: false, text: "পুরো পাশ ফিরে দাঁড়ান (বাম বা ডান কাঁধ ক্যামেরার দিকে)" });
    else checks.push({ ok: true, text: "পাশ ফিরে আছেন" });
  }

  if (tilt) {
    const off = Math.abs(tilt.beta - 90);
    const side = Math.abs(tilt.gamma);
    checks.push(off < 12 && side < 8
      ? { ok: true, text: "ফোন সোজা আছে" }
      : { ok: false, text: off >= 12 ? "ফোন খাড়া করে সোজা ধরুন (সামনে-পেছনে কাত হয়ে আছে)" : "ফোন সোজা ধরুন (একপাশে কাত হয়ে আছে)" });
  }
  return { checks, allOk: checks.every((c) => c.ok) };
}

export class LiveCamera {
  constructor(root) {
    this.root = root;
    this.$ = (sel) => root.querySelector(sel);
    this.video = this.$(".cam-video");
    this.overlay = this.$(".cam-overlay");
    this.stage = this.$(".cam-stage");
    this.facing = "environment";
    this.stream = null;
    this.running = false;
    this.landmarker = null;
    this.lastLm = null;
    this.okSince = 0;
    this.countdown = null;
    this.auto = true;
    this.tilt = null;
    this.history = [];
    this._onOrient = (e) => {
      if (e.beta == null) return;
      // Normalise for landscape-locked devices: we only guide in portrait.
      this.tilt = { beta: e.beta, gamma: e.gamma };
    };
    this._onResize = () => this.fitStage();

    this.$(".cam-close").addEventListener("click", () => this.close(null));
    this.$(".cam-flip").addEventListener("click", () => this.flip());
    this.$(".cam-shutter").addEventListener("click", () => this.capture());
    this.$(".cam-auto").addEventListener("click", () => this.setAuto(!this.auto));
    this.$(".cam-retake").addEventListener("click", () => this.retake());
    this.$(".cam-use").addEventListener("click", () => this.close(this.capturedFile));
  }

  /** Opens the camera. Resolves with a File, or null if the user closed it. */
  open(pose) {
    this.pose = pose;
    this.$(".cam-title").textContent = pose === "front" ? "সামনের ছবি" : "পাশের ছবি";
    this.$(".cam-guide").dataset.pose = pose;
    this.root.hidden = false;
    document.body.classList.add("cam-open");
    this.showReview(false);
    this.setAuto(this.auto);
    window.addEventListener("resize", this._onResize);
    this.requestTilt();
    return new Promise(async (resolve, reject) => {
      this.resolve = resolve;
      try {
        await this.start();
      } catch (err) {
        this.teardown();
        reject(err);
        return;
      }
      initLivePoseModel()
        .then((lmk) => { this.landmarker = lmk; this.setStatus("info", "শরীর খোঁজা হচ্ছে…"); })
        .catch(() => this.setStatus("info", "লাইভ গাইড চালু হয়নি — নিজে দেখে ছবি তুলুন (নিচের বোতাম)"));
    });
  }

  async requestTilt() {
    try {
      if (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
        const r = await DeviceOrientationEvent.requestPermission(); // iOS, needs a user tap (we are inside one)
        if (r !== "granted") return;
      }
      window.addEventListener("deviceorientation", this._onOrient);
    } catch { /* tilt guide is optional */ }
  }

  async start() {
    this.stopStream();
    this.setStatus("info", "ক্যামেরা চালু হচ্ছে…");
    const constraints = (facing) => ({
      audio: false,
      video: { facingMode: { ideal: facing }, width: { ideal: 1920 }, height: { ideal: 1920 } },
    });
    try {
      this.stream = await navigator.mediaDevices.getUserMedia(constraints(this.facing));
    } catch (e) {
      if (e && (e.name === "OverconstrainedError" || e.name === "NotFoundError")) {
        this.stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      } else throw e;
    }
    const track = this.stream.getVideoTracks()[0];
    const settings = track?.getSettings?.() || {};
    this.mirror = settings.facingMode ? settings.facingMode === "user" : this.facing === "user";
    this.stage.classList.toggle("mirror", this.mirror);
    this.video.srcObject = this.stream;
    await this.video.play();
    await new Promise((r) => (this.video.videoWidth ? r() : this.video.addEventListener("loadedmetadata", r, { once: true })));
    this.fitStage();
    this.running = true;
    this.loop();
  }

  fitStage() {
    const vw = this.video.videoWidth, vh = this.video.videoHeight;
    if (!vw) return;
    const box = this.$(".cam-view").getBoundingClientRect();
    const s = Math.min(box.width / vw, box.height / vh);
    this.stage.style.width = `${Math.floor(vw * s)}px`;
    this.stage.style.height = `${Math.floor(vh * s)}px`;
    this.overlay.width = vw;
    this.overlay.height = vh;
  }

  async flip() {
    this.facing = this.facing === "user" ? "environment" : "user";
    this.cancelCountdown();
    try { await this.start(); } catch { this.setStatus("bad", "অন্য ক্যামেরা চালু করা যায়নি"); }
  }

  setAuto(on) {
    this.auto = on;
    const b = this.$(".cam-auto");
    b.setAttribute("aria-pressed", String(on));
    b.querySelector("span").textContent = on ? "অটো ছবি: চালু" : "অটো ছবি: বন্ধ";
    if (!on) this.cancelCountdown();
  }

  loop() {
    if (!this.running) return;
    const now = performance.now();
    if (this.landmarker && this.video.readyState >= 2 && now - (this.lastDetect || 0) > 90) {
      this.lastDetect = now;
      try {
        const r = this.landmarker.detectForVideo(this.video, now);
        this.lastLm = r.landmarks && r.landmarks[0] ? r.landmarks[0] : null;
      } catch { this.lastLm = null; }
      this.update(now);
    }
    requestAnimationFrame(() => this.loop());
  }

  update(now) {
    const lm = this.lastLm;
    const { checks, allOk } = evaluatePose(lm, this.pose, this.tilt);

    // Stillness: the hips must not move much over the last ~0.6 s
    let still = true;
    if (lm) {
      const hx = (lm[L.L_HIP].x + lm[L.R_HIP].x) / 2, hy = (lm[L.L_HIP].y + lm[L.R_HIP].y) / 2;
      this.history.push({ t: now, x: hx, y: hy });
      this.history = this.history.filter((h) => now - h.t < 600);
      const xs = this.history.map((h) => h.x), ys = this.history.map((h) => h.y);
      still = Math.max(...xs) - Math.min(...xs) < 0.02 && Math.max(...ys) - Math.min(...ys) < 0.02;
    } else this.history = [];
    if (allOk && !still) checks.push({ ok: false, text: "স্থির হয়ে দাঁড়ান" });
    const ready = allOk && still;

    this.draw(lm, ready);
    const firstBad = checks.find((c) => !c.ok);
    const list = this.$(".cam-checks");
    list.innerHTML = checks.map((c) => `<li class="${c.ok ? "ok" : "no"}">${c.ok ? "✓" : "!"} ${c.text}</li>`).join("");

    if (this.countdown) {
      if (!ready) { this.cancelCountdown(); this.setStatus("warn", firstBad ? firstBad.text : "নড়বেন না"); }
      return;
    }
    if (ready) {
      this.setStatus("good", this.auto ? "দারুণ! এভাবেই থাকুন…" : "সব ঠিক আছে — ছবি তুলুন");
      if (!this.okSince) this.okSince = now;
      if (this.auto && now - this.okSince > 700) this.startCountdown();
    } else {
      this.okSince = 0;
      this.setStatus(lm ? "warn" : "info", firstBad ? firstBad.text : "");
    }
  }

  draw(lm, ready) {
    const c = this.overlay, ctx = c.getContext("2d");
    const w = c.width, h = c.height;
    ctx.clearRect(0, 0, w, h);
    // head / feet target lines
    ctx.setLineDash([Math.max(8, w / 60), Math.max(6, w / 80)]);
    ctx.lineWidth = Math.max(2, w / 300);
    ctx.strokeStyle = "rgba(255,255,255,.55)";
    for (const y of [0.04, 0.96]) {
      ctx.beginPath(); ctx.moveTo(w * 0.15, h * y); ctx.lineTo(w * 0.85, h * y); ctx.stroke();
    }
    ctx.setLineDash([]);
    if (!lm) return;
    const color = ready ? "#34d27b" : "#ffb020";
    ctx.strokeStyle = color; ctx.fillStyle = color;
    ctx.lineWidth = Math.max(3, w / 160);
    ctx.lineCap = "round";
    for (const [a, b] of BONES) {
      if (vis(lm[a]) < 0.3 || vis(lm[b]) < 0.3) continue;
      ctx.beginPath(); ctx.moveTo(lm[a].x * w, lm[a].y * h); ctx.lineTo(lm[b].x * w, lm[b].y * h); ctx.stroke();
    }
    for (const i of [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
      if (vis(lm[i]) < 0.3) continue;
      ctx.beginPath(); ctx.arc(lm[i].x * w, lm[i].y * h, Math.max(4, w / 120), 0, Math.PI * 2); ctx.fill();
    }
  }

  startCountdown() {
    let n = 3;
    const el = this.$(".cam-count");
    const tick = () => {
      if (n === 0) { this.cancelCountdown(); this.capture(); return; }
      el.textContent = n; el.hidden = false;
      el.classList.remove("pop"); void el.offsetWidth; el.classList.add("pop");
      beep(n === 1 ? 880 : 660);
      if (navigator.vibrate) navigator.vibrate(40);
      n--;
      this.countdown = setTimeout(tick, 1000);
    };
    this.countdown = setTimeout(tick, 0);
  }

  cancelCountdown() {
    clearTimeout(this.countdown);
    this.countdown = null;
    this.okSince = 0;
    this.$(".cam-count").hidden = true;
  }

  async capture() {
    if (!this.video.videoWidth) return;
    this.cancelCountdown();
    const c = document.createElement("canvas");
    c.width = this.video.videoWidth;
    c.height = this.video.videoHeight;
    c.getContext("2d").drawImage(this.video, 0, 0); // un-mirrored: real-world left/right
    const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.93));
    if (!blob) return;
    beep(1200, 0.08);
    this.capturedFile = new File([blob], `${this.pose}-camera.jpg`, { type: "image/jpeg" });
    this.$(".cam-review img").src = URL.createObjectURL(blob);
    this.running = false;
    this.showReview(true);
  }

  retake() {
    this.showReview(false);
    this.running = true;
    this.history = [];
    this.loop();
  }

  showReview(on) {
    this.$(".cam-review").hidden = !on;
    this.$(".cam-controls").hidden = on;
  }

  setStatus(kind, text) {
    const s = this.$(".cam-status");
    s.className = `cam-status ${kind}`;
    s.textContent = text;
  }

  stopStream() {
    this.running = false;
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.stream = null;
  }

  teardown() {
    this.cancelCountdown();
    this.stopStream();
    window.removeEventListener("resize", this._onResize);
    window.removeEventListener("deviceorientation", this._onOrient);
    this.tilt = null;
    this.lastLm = null;
    this.root.hidden = true;
    document.body.classList.remove("cam-open");
  }

  close(file) {
    this.teardown();
    const r = this.resolve;
    this.resolve = null;
    if (r) r(file || null);
  }
}

let audioCtx = null;
function beep(freq = 660, dur = 0.12) {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const o = audioCtx.createOscillator(), g = audioCtx.createGain();
    o.frequency.value = freq; g.gain.value = 0.08;
    o.connect(g); g.connect(audioCtx.destination);
    o.start(); o.stop(audioCtx.currentTime + dur);
  } catch { /* sound is optional */ }
}
