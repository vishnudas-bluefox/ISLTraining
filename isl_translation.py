#!/usr/bin/env python3
"""
Indian Sign Language (ISL) Translation System -> Live Video

Pipeline:
  1. MediaPipe Hand Landmarker  -> 21 hand keypoints per frame
  2. Feature engineering        -> 96-dim vector (coords + angles + distances)
  3. Dense NN classifier        -> letter (trained via train_model.py)
  4. WordAssembler              -> letters -> words -> sentence

First time setup:
    pip install -r requirements.txt
    python train_model.py          # builds isl_model.keras

Run:
    python isl_translation.py

Controls:
    Q / ESC  -> quit    C -> clear    SPACE -> force word break
"""

import os
import sys
import time
import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision

from isl_features import extract_features, landmarks_to_numpy


# -> Config ->

BASE             = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL_PATH  = os.path.join(BASE, "hand_landmarker.task")
ISL_MODEL_PATH   = os.path.join(BASE, "isl_model.keras")
CLASSES_PATH     = os.path.join(BASE, "label_classes.npy")

# Common English words used for prefix-based suggestions
WORD_LIST = sorted([
    "a", "about", "above", "after", "again", "all", "also", "am", "an", "and",
    "any", "are", "as", "at", "back", "be", "because", "been", "before", "big",
    "but", "by", "call", "came", "can", "come", "could", "day", "did", "do",
    "does", "done", "down", "each", "eat", "even", "every", "find", "first",
    "for", "from", "get", "give", "go", "good", "got", "had", "has", "have",
    "he", "help", "her", "here", "him", "his", "home", "how",
    "i", "if", "in", "into", "is", "it", "its",
    "just", "keep", "know", "last", "left", "like", "little", "long", "look",
    "made", "make", "me", "more", "most", "my",
    "name", "need", "new", "next", "no", "not", "now",
    "of", "off", "old", "on", "one", "only", "open", "or", "other", "our", "out", "over", "own",
    "people", "place", "play", "put",
    "right", "run",
    "said", "same", "say", "see", "she", "should", "so", "some", "soon", "still", "such",
    "take", "tell", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "think", "this", "those", "through", "time", "to", "too", "two",
    "under", "up", "us", "use",
    "very",
    "walk", "want", "was", "water", "way", "we", "well", "went", "were",
    "what", "when", "where", "which", "while", "who", "will", "with", "word", "work", "would", "write",
    "years", "yes", "you", "your",
    # people / family
    "boy", "girl", "man", "woman", "child", "baby", "family",
    "mother", "father", "sister", "brother", "friend",
    # common nouns
    "school", "teacher", "food", "house", "car", "book",
    "hand", "eye", "face", "head", "body",
    # feelings / greetings
    "happy", "sad", "love", "thank", "sorry", "please",
    "hello", "bye", "stop",
    # verbs
    "drink", "sleep", "sit", "stand", "read", "learn",
    "understand", "feel", "hear", "speak", "sign",
    # misc
    "language", "india", "english", "name", "number",
])


# -> Startup checks ->

def check_models():
    """Verify both model files exist locally."""
    if not os.path.exists(HAND_MODEL_PATH):
        print(f"ERROR: hand_landmarker.task not found at {HAND_MODEL_PATH}")
        print("Place the hand_landmarker.task file in the same folder as this script.")
        sys.exit(1)
    print(f"Hand model  : {HAND_MODEL_PATH}")
    if not os.path.exists(ISL_MODEL_PATH):
        print(f"ERROR: isl_model.keras not found at {ISL_MODEL_PATH}")
        print("Run  python train_model.py  once to generate it.")
        sys.exit(1)
    if not os.path.exists(CLASSES_PATH):
        print(f"ERROR: label_classes.npy not found at {CLASSES_PATH}")
        print("Run  python train_model.py  once to generate it.")
        sys.exit(1)
    print(f"ISL model   : {ISL_MODEL_PATH}")


# -> Load ISL Keras classifier ->

def load_isl_model():
    """Load the Keras Dense NN classifier and class labels."""
    import keras

    print(f"Loading ISL model: {ISL_MODEL_PATH} ...", end=" ", flush=True)
    model = keras.models.load_model(ISL_MODEL_PATH)
    classes = list(np.load(CLASSES_PATH, allow_pickle=True))
    print("done.")
    print(f"  Classes ({len(classes)}): {classes}")
    return {"model": model, "classes": classes}


# -> Landmark feature extraction and classification ->

def predict_from_landmarks(all_hand_landmarks, model_bundle, threshold=0.45):
    """
    Classify the letter from hand landmarks using enhanced features + Dense NN.
    Returns (label, confidence) or (None, 0.0) when confidence < threshold.
    """
    model   = model_bundle["model"]
    classes = model_bundle["classes"]

    lms_np = landmarks_to_numpy(all_hand_landmarks[0])
    feats  = extract_features(lms_np)
    proba  = model.predict(feats[np.newaxis, :], verbose=0)[0]
    idx    = int(np.argmax(proba))
    conf   = float(proba[idx])
    if conf < threshold:
        return None, 0.0
    return classes[idx], conf


# -> Letter -> Word assembler ->

class WordAssembler:
    """
    Time-based letter confirmation: hold the same gesture for `confirm_secs`
    (default 3 s) to lock in a character.  A gap of `gap_secs` without any
    detection finalises the current word.
    """

    def __init__(self, confirm_secs=3.0, gap_secs=1.5, cooldown_secs=1.5):
        self.confirm_secs  = confirm_secs
        self.gap_secs      = gap_secs
        self.cooldown_secs = cooldown_secs

        self._current: str | None        = None
        self._start_time: float | None   = None
        self._last_detect_time: float | None = None
        self._last_confirmed: str | None = None
        self._cooldown_until: float      = 0.0

        self.current_word    = ""
        self.confirmed_chars: list[str] = []
        self.sentence: list[str] = []

    def update(self, letter):
        now = time.time()
        new_letter = None
        new_word   = None

        if letter is None:
            if (self._last_detect_time
                    and (now - self._last_detect_time) >= self.gap_secs
                    and self.current_word):
                new_word = self.current_word
                self.sentence.append(self.current_word)
                self.current_word    = ""
                self.confirmed_chars = []
                self._last_confirmed = None
            self._current    = None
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
                self.current_word   += letter
                self.confirmed_chars.append(letter)
                new_letter           = letter
                self._start_time     = now
        else:
            self._current        = letter
            self._start_time     = now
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
            self.current_word    = ""
            self.confirmed_chars = []

    def clear(self):
        self.__init__(self.confirm_secs, self.gap_secs, self.cooldown_secs)


# -> Landmark drawing (no mp.solutions needed) ->

_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]

def draw_landmarks(frame, hand_landmarks):
    h, w = frame.shape[:2]
    pts  = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for a, b in _CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (100, 200, 255), 2)
    for p in pts:
        cv2.circle(frame, p, 5, (0, 230, 100), -1)


# -> Main ->

def run():
    check_models()
    isl_model = load_isl_model()

    options = _mp_vision.HandLandmarkerOptions(
        base_options=_mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=_mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # -- OpenCV webcam (portable across machines) -----------------------------
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)   # DSHOW backend on Windows
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)              # fallback (Linux / Mac)
    if not cap.isOpened():
        print("ERROR: Cannot open camera. Make sure a webcam is connected.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("Camera ready.")

    assembler = WordAssembler(confirm_secs=3.0, gap_secs=1.5, cooldown_secs=1.5)

    print("\n-- ISL Letter -> Word Translation  (Dense NN) --")
    print("Hold any ISL alphabet sign steady in front of camera.")
    print("  3 s hold  ->  letter confirmed")
    print("  1.5 s gap ->  word completed")
    print("Click a suggestion to accept it.")
    print("Controls:  Q / ESC = quit   C = clear   SPACE = force word break\n")

    PANEL_W          = 220
    WIN_NAME         = "ISL Translation  (Q=quit  C=clear  SPACE=word-break)"
    clicked_word     = [None]   # mutable container used by mouse callback
    suggestion_rects = []       # list of (x1,y1,x2,y2,word) in combined-frame coords

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for (rx1, ry1, rx2, ry2, word) in suggestion_rects:
                if rx1 <= x <= rx2 and ry1 <= y <= ry2:
                    clicked_word[0] = word
                    break

    cv2.namedWindow(WIN_NAME)
    cv2.setMouseCallback(WIN_NAME, on_mouse)

    with _mp_vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera read failed.")
                break

            # -- Handle suggestion click --------------------------------------
            if clicked_word[0]:
                assembler.sentence.append(clicked_word[0])
                assembler.current_word = ""
                assembler._current     = None
                assembler._count       = 0
                print(f"  Selected: {clicked_word[0]}")
                print(f"  Sentence: {' '.join(assembler.sentence)}")
                clicked_word[0] = None

            frame  = cv2.flip(frame, 1)   # mirror for natural selfie view
            h, w   = frame.shape[:2]
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_img)

            letter_raw = None
            conf_raw   = 0.0

            if result.hand_landmarks:
                # Draw all detected hands (1 or 2)
                for lms in result.hand_landmarks:
                    draw_landmarks(frame, lms)

                letter_raw, conf_raw = predict_from_landmarks(result.hand_landmarks, isl_model)

                # Bounding box computed from landmarks for visual feedback
                all_pts = [(int(lm.x * w), int(lm.y * h))
                           for lms in result.hand_landmarks for lm in lms]
                bx1 = max(0, min(p[0] for p in all_pts) - 20)
                by1 = max(0, min(p[1] for p in all_pts) - 20)
                bx2 = min(w, max(p[0] for p in all_pts) + 20)
                by2 = min(h, max(p[1] for p in all_pts) + 20)
                col = (0, 200, 255) if letter_raw else (150, 150, 150)
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), col, 2)
                if letter_raw:
                    cv2.putText(frame, f"{letter_raw}  {conf_raw:.0%}",
                                (bx1, max(by1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)

            new_letter, new_word = assembler.update(letter_raw)

            # -- HUD overlay --------------------------------------------------
            detect_str = letter_raw if letter_raw else "-"
            cv2.putText(frame, f"Detecting: {detect_str}", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 180), 2)
            cv2.putText(frame, f"Word:  {assembler.current_word}_",
                        (10, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 220, 0), 2)

            progress = assembler.hold_progress
            if progress > 0 and assembler._current:
                bar_w, bar_h, bar_x, bar_y = 200, 14, 10, 80
                cv2.rectangle(frame, (bar_x, bar_y),
                              (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
                fill_w = int(bar_w * progress)
                bar_col = (0, 255, 0) if progress >= 1.0 else (0, 180, 255)
                cv2.rectangle(frame, (bar_x, bar_y),
                              (bar_x + fill_w, bar_y + bar_h), bar_col, -1)
                secs_left = max(0, assembler.confirm_secs
                                - (time.time() - assembler._start_time))
                cv2.putText(frame, f"{secs_left:.1f}s",
                            (bar_x + bar_w + 8, bar_y + 12),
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

            # -- Suggestions panel (right side) --------------------------------
            panel = np.full((h, PANEL_W, 3), (30, 30, 30), dtype=np.uint8)
            cv2.putText(panel, "Suggestions", (8, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
            cv2.line(panel, (0, 32), (PANEL_W, 32), (60, 60, 60), 1)

            prefix  = assembler.current_word.lower()
            matches = [wd for wd in WORD_LIST
                       if wd.startswith(prefix)][:5] if prefix else []

            suggestion_rects.clear()
            if matches:
                for i, word in enumerate(matches):
                    btn_y1 = 42 + i * 52
                    btn_y2 = btn_y1 + 42
                    cv2.rectangle(panel, (8, btn_y1), (PANEL_W - 8, btn_y2),
                                  (50, 90, 160), -1)
                    cv2.rectangle(panel, (8, btn_y1), (PANEL_W - 8, btn_y2),
                                  (80, 130, 210), 1)
                    cv2.putText(panel, word, (14, btn_y1 + 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 1)
                    # store in combined-frame coordinates (panel starts at x=w)
                    suggestion_rects.append((w + 8, btn_y1, w + PANEL_W - 8, btn_y2, word))
            else:
                cv2.putText(panel, "Start signing...", (8, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 90, 90), 1)

            # Combine camera frame + suggestions panel side by side
            combined = np.hstack([frame, panel])

            if new_letter:
                print(f"  Letter confirmed: {new_letter}")
            if new_word:
                print(f"  >> Word: {new_word}")
                print(f"     Sentence: {' '.join(assembler.sentence)}")

            cv2.imshow(WIN_NAME, combined)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('c'):
                assembler.clear()
                print("Cleared.")
            elif key == ord(' '):
                assembler.flush_word()
                print(f"  Sentence: {' '.join(assembler.sentence)}")

    cap.release()
    cv2.destroyAllWindows()
    assembler.flush_word()
    if assembler.sentence:
        print(f"\nFinal sentence: {' '.join(assembler.sentence)}")


if __name__ == "__main__":
    run()
