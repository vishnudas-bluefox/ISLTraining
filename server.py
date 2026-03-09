"""
FastAPI server for ISL (Indian Sign Language) translation.

Endpoints:
  WS  /ws/video       – Client sends raw video frames (binary JPEG/PNG).
                         Server processes them through the ISL pipeline and
                         stores the annotated frame for streaming.
  GET /video_feed      – MJPEG stream of annotated frames with hand landmarks,
                         bounding boxes, detected letters, and word assembly.
  GET /state           – JSON snapshot of the current assembler state.
  GET /                – Minimal test page that shows the MJPEG stream.

Run:
    uvicorn server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse

from isl_features import extract_features, landmarks_to_numpy

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL_PATH = os.path.join(BASE, "hand_landmarker.task")
ISL_MODEL_PATH = os.path.join(BASE, "isl_model.keras")
CLASSES_PATH = os.path.join(BASE, "label_classes.npy")

_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# ---------------------------------------------------------------------------
# Shared mutable state
# ---------------------------------------------------------------------------
latest_frame: bytes | None = None
frame_event = asyncio.Event()
assembler_state: dict = {"detecting": None, "word": "", "confirmed_chars": [], "hold_progress": 0, "sentence": []}

# ---------------------------------------------------------------------------
# ML helpers (reused from isl_translation.py)
# ---------------------------------------------------------------------------

def _check_models():
    for path, label in [
        (HAND_MODEL_PATH, "hand_landmarker.task"),
        (ISL_MODEL_PATH, "isl_model.keras"),
        (CLASSES_PATH, "label_classes.npy"),
    ]:
        if not os.path.exists(path):
            print(f"ERROR: {label} not found at {path}")
            sys.exit(1)
    print("All model files found.")


def _load_isl_model():
    import keras
    model = keras.models.load_model(ISL_MODEL_PATH)
    classes = list(np.load(CLASSES_PATH, allow_pickle=True))
    print(f"ISL model loaded – {len(classes)} classes: {classes}")
    return {"model": model, "classes": classes}


def _predict(hand_landmarks, bundle, threshold=0.45):
    lms_np = landmarks_to_numpy(hand_landmarks[0])
    feats = extract_features(lms_np)
    proba = bundle["model"].predict(feats[np.newaxis, :], verbose=0)[0]
    idx = int(np.argmax(proba))
    conf = float(proba[idx])
    if conf < threshold:
        return None, 0.0
    return bundle["classes"][idx], conf


def _draw_landmarks(frame, hand_landmarks):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for a, b in _CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (100, 200, 255), 2)
    for p in pts:
        cv2.circle(frame, p, 5, (0, 230, 100), -1)


# ---------------------------------------------------------------------------
# Word assembler (same logic as isl_translation.py)
# ---------------------------------------------------------------------------

class WordAssembler:
    """
    Time-based letter confirmation: hold the same gesture for `confirm_secs`
    (default 3 s) to lock in a character.  A gap of `gap_secs` without any
    detection finalises the current word.
    """

    def __init__(self, confirm_secs=3.0, gap_secs=1.5, cooldown_secs=1.5):
        self.confirm_secs = confirm_secs
        self.gap_secs = gap_secs
        self.cooldown_secs = cooldown_secs

        self._current: str | None = None
        self._start_time: float | None = None
        self._last_detect_time: float | None = None
        self._last_confirmed: str | None = None
        self._cooldown_until: float = 0.0

        self.current_word = ""
        self.confirmed_chars: list[str] = []
        self.sentence: list[str] = []

    def update(self, letter):
        now = time.time()
        new_letter = None
        new_word = None

        if letter is None:
            if (self._last_detect_time
                    and (now - self._last_detect_time) >= self.gap_secs
                    and self.current_word):
                new_word = self.current_word
                self.sentence.append(self.current_word)
                self.current_word = ""
                self.confirmed_chars = []
                self._last_confirmed = None
            self._current = None
            self._start_time = None
            return new_letter, new_word

        self._last_detect_time = now

        if letter == self._current:
            elapsed = (now - self._start_time) if self._start_time else 0
            if (elapsed >= self.confirm_secs
                    and now >= self._cooldown_until
                    and letter != self._last_confirmed):
                self._last_confirmed = letter
                self._cooldown_until = now + self.cooldown_secs
                self.current_word += letter
                self.confirmed_chars.append(letter)
                new_letter = letter
                self._start_time = now
        else:
            self._current = letter
            self._start_time = now
            self._last_confirmed = None

        return new_letter, new_word

    @property
    def hold_progress(self) -> float:
        """0.0 – 1.0 indicating how close to confirming the current letter."""
        if self._current and self._start_time:
            return min((time.time() - self._start_time) / self.confirm_secs, 1.0)
        return 0.0

    def flush_word(self):
        if self.current_word:
            self.sentence.append(self.current_word)
            self.current_word = ""
            self.confirmed_chars = []

    def clear(self):
        self.__init__(self.confirm_secs, self.gap_secs, self.cooldown_secs)


# ---------------------------------------------------------------------------
# Application lifespan – load models once at startup
# ---------------------------------------------------------------------------
isl_bundle: dict = {}
landmarker: _mp_vision.HandLandmarker | None = None
assembler = WordAssembler()


@asynccontextmanager
async def lifespan(application: FastAPI):
    global isl_bundle, landmarker
    _check_models()
    isl_bundle = _load_isl_model()

    options = _mp_vision.HandLandmarkerOptions(
        base_options=_mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=_mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = _mp_vision.HandLandmarker.create_from_options(options)
    print("Server ready.")
    yield
    if landmarker:
        landmarker.close()


app = FastAPI(title="ISL Translation Server", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Frame processing pipeline
# ---------------------------------------------------------------------------

def process_frame(raw_bytes: bytes) -> bytes:
    """Decode frame, run detection, draw overlays, return JPEG bytes."""
    global latest_frame, assembler_state

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if frame is None:
        return b""

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_img)

    letter_raw = None
    conf_raw = 0.0

    if result.hand_landmarks:
        for lms in result.hand_landmarks:
            _draw_landmarks(frame, lms)

        letter_raw, conf_raw = _predict(result.hand_landmarks, isl_bundle)

        all_pts = [
            (int(lm.x * w), int(lm.y * h))
            for lms in result.hand_landmarks
            for lm in lms
        ]
        bx1 = max(0, min(p[0] for p in all_pts) - 20)
        by1 = max(0, min(p[1] for p in all_pts) - 20)
        bx2 = min(w, max(p[0] for p in all_pts) + 20)
        by2 = min(h, max(p[1] for p in all_pts) + 20)
        col = (0, 200, 255) if letter_raw else (150, 150, 150)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), col, 2)
        if letter_raw:
            cv2.putText(
                frame, f"{letter_raw}  {conf_raw:.0%}",
                (bx1, max(by1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2,
            )

    new_letter, new_word = assembler.update(letter_raw)

    detect_str = letter_raw if letter_raw else "-"
    cv2.putText(frame, f"Detecting: {detect_str}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 180), 2)
    cv2.putText(frame, f"Word:  {assembler.current_word}_", (10, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 220, 0), 2)

    progress = assembler.hold_progress
    if progress > 0 and assembler._current:
        bar_w, bar_h, bar_x, bar_y = 200, 14, 10, 80
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (60, 60, 60), -1)
        fill_w = int(bar_w * progress)
        bar_col = (0, 255, 0) if progress >= 1.0 else (0, 180, 255)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h),
                      bar_col, -1)
        secs_left = max(0, assembler.confirm_secs - (time.time() - assembler._start_time))
        cv2.putText(frame, f"{secs_left:.1f}s", (bar_x + bar_w + 8, bar_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    if assembler.confirmed_chars:
        chars_str = " > ".join(assembler.confirmed_chars)
        cv2.putText(frame, f"Chars: [{chars_str}]", (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 255, 180), 2)

    sentence_str = " ".join(assembler.sentence)
    if len(sentence_str) > 55:
        sentence_str = "..." + sentence_str[-54:]
    cv2.rectangle(frame, (0, h - 52), (w, h), (20, 20, 20), -1)
    cv2.putText(frame, sentence_str, (10, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2)

    assembler_state = {
        "detecting": letter_raw,
        "confidence": round(conf_raw, 3),
        "hold_progress": round(progress, 2),
        "word": assembler.current_word,
        "confirmed_chars": list(assembler.confirmed_chars),
        "sentence": list(assembler.sentence),
    }

    _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return jpeg.tobytes()


# ---------------------------------------------------------------------------
# WebSocket – receive video frames
# ---------------------------------------------------------------------------

@app.websocket("/ws/video")
async def ws_video(ws: WebSocket):
    global latest_frame
    await ws.accept()
    print("WebSocket client connected.")
    try:
        while True:
            data = await ws.receive_bytes()
            annotated = await asyncio.to_thread(process_frame, data)
            if annotated:
                latest_frame = annotated
                frame_event.set()
    except WebSocketDisconnect:
        print("WebSocket client disconnected.")


# ---------------------------------------------------------------------------
# MJPEG stream – serve annotated frames
# ---------------------------------------------------------------------------

async def _mjpeg_generator():
    while True:
        await frame_event.wait()
        frame_event.clear()
        if latest_frame:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + latest_frame
                + b"\r\n"
            )


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ---------------------------------------------------------------------------
# JSON state endpoint
# ---------------------------------------------------------------------------

@app.get("/state")
async def state():
    return JSONResponse(assembler_state)


# ---------------------------------------------------------------------------
# Minimal HTML page for quick testing
# ---------------------------------------------------------------------------

TEST_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ISL Translation – Live</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #111; color: #eee; font-family: system-ui, sans-serif;
         display: flex; flex-direction: column; align-items: center; padding: 1.5rem; gap: 1rem; }
  h1 { font-size: 1.4rem; font-weight: 500; }
  .container { display: flex; gap: 1.5rem; flex-wrap: wrap; justify-content: center; }
  .panel { background: #1a1a1a; border-radius: 10px; padding: 1rem;
           display: flex; flex-direction: column; align-items: center; gap: .6rem; }
  .panel h2 { font-size: .95rem; color: #888; font-weight: 400; }
  video, img { border-radius: 8px; max-width: 640px; width: 100%; }
  #state { font-family: 'SF Mono', monospace; font-size: .85rem; color: #ccc;
           background: #0a0a0a; padding: .8rem 1rem; border-radius: 6px; min-width: 340px;
           line-height: 1.6; }
  #state b { color: #8f8; }
  .progress-bar { display: inline-block; width: 160px; height: 10px; background: #333;
                  border-radius: 5px; overflow: hidden; vertical-align: middle; }
  .progress-fill { height: 100%; border-radius: 5px; transition: width 0.3s; }
  .char-list { display: flex; gap: 4px; flex-wrap: wrap; margin-top: 2px; }
  .char-badge { background: #2a6; color: #fff; padding: 2px 8px; border-radius: 4px;
                font-size: .8rem; font-weight: 600; }
  .word-badge { background: #36c; color: #fff; padding: 2px 10px; border-radius: 4px;
                font-size: .82rem; margin-right: 4px; }
  button { padding: .5rem 1.2rem; border: none; border-radius: 6px; cursor: pointer;
           background: #2a6; color: #fff; font-size: .9rem; }
  button:hover { background: #3b7; }
  button.stop { background: #a33; }
  button.stop:hover { background: #c44; }
  .controls { display: flex; gap: .6rem; }
</style>
</head>
<body>
<h1>ISL Translation Server</h1>
<div class="container">
  <div class="panel">
    <h2>Camera Input</h2>
    <video id="cam" autoplay muted playsinline></video>
    <div class="controls">
      <button id="startBtn" onclick="startStream()">Start Streaming</button>
      <button id="stopBtn" class="stop" onclick="stopStream()" disabled>Stop</button>
    </div>
  </div>
  <div class="panel">
    <h2>Annotated Output</h2>
    <img id="feed" alt="waiting for frames…">
    <pre id="state">Waiting…</pre>
  </div>
</div>
<script>
let ws, interval, stateInterval;
let videoReady = false;
const cam = document.getElementById("cam");
const canvas = document.createElement("canvas");
const statusEl = document.getElementById("state");

function log(msg) { statusEl.textContent = msg; }

cam.addEventListener("loadedmetadata", () => { videoReady = true; });

async function startStream() {
  const startBtn = document.getElementById("startBtn");
  const stopBtn  = document.getElementById("stopBtn");
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      log("Error: Camera API unavailable. Open this page at http://localhost:8000");
      return;
    }
    log("Requesting camera access...");
    const stream = await navigator.mediaDevices.getUserMedia(
      { video: { width: 640, height: 480 } }
    );
    cam.srcObject = stream;
    await cam.play();
    log("Camera ready. Connecting WebSocket...");

    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(proto + "://" + location.host + "/ws/video");
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      log("Connected. Streaming frames...");
      startBtn.disabled = true;
      stopBtn.disabled  = false;
      document.getElementById("feed").src = "/video_feed?" + Date.now();
      interval      = setInterval(sendFrame, 100);
      stateInterval = setInterval(fetchState, 500);
    };
    ws.onerror = (e) => { log("WebSocket error – see browser console."); console.error(e); };
    ws.onclose = () => stopStream();
  } catch (err) {
    log("Error: " + err.message);
    console.error(err);
  }
}

function sendFrame() {
  if (!ws || ws.readyState !== 1 || !videoReady) return;
  if (cam.videoWidth === 0 || cam.videoHeight === 0) return;
  canvas.width  = cam.videoWidth;
  canvas.height = cam.videoHeight;
  canvas.getContext("2d").drawImage(cam, 0, 0);
  canvas.toBlob(blob => {
    if (blob && ws && ws.readyState === 1) {
      blob.arrayBuffer().then(buf => ws.send(buf));
    }
  }, "image/jpeg", 0.8);
}

async function fetchState() {
  try {
    const r = await fetch("/state");
    const d = await r.json();
    let h = '';
    h += `<b>Detecting:</b> ${d.detecting || '—'}`;
    if (d.confidence) h += `  (${(d.confidence*100).toFixed(0)}%)`;
    h += '\\n';
    if (d.hold_progress > 0) {
      const pct = (d.hold_progress * 100).toFixed(0);
      const col = d.hold_progress >= 1 ? '#0f0' : '#0bf';
      h += `<b>Hold:</b> <span class="progress-bar"><span class="progress-fill" style="width:${pct}%;background:${col}"></span></span> ${pct}%\\n`;
    }
    h += `<b>Word:</b>  ${d.word || ''}_\\n`;
    if (d.confirmed_chars && d.confirmed_chars.length) {
      h += `<b>Chars:</b> <span class="char-list">`;
      d.confirmed_chars.forEach((c, i) => {
        if (i > 0) h += ' <span style="color:#666">›</span> ';
        h += `<span class="char-badge">${c}</span>`;
      });
      h += `</span>\\n`;
    }
    if (d.sentence && d.sentence.length) {
      h += `<b>Words:</b> `;
      d.sentence.forEach(w => { h += `<span class="word-badge">${w}</span>`; });
      h += '\\n';
    }
    statusEl.innerHTML = h;
  } catch {}
}

function stopStream() {
  clearInterval(interval);
  clearInterval(stateInterval);
  if (ws) { ws.onclose = null; ws.close(); ws = null; }
  if (cam.srcObject) {
    cam.srcObject.getTracks().forEach(t => t.stop());
    cam.srcObject = null;
  }
  videoReady = false;
  document.getElementById("startBtn").disabled = false;
  document.getElementById("stopBtn").disabled  = true;
  log("Stopped.");
}
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return TEST_PAGE
