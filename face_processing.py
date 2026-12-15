import os
import time
import threading
import queue

import cv2

# Lightweight, CPU-only privacy fallback for free hosting.
# This detects faces with OpenCV's bundled Haar cascade and blurs every
# detected face. It deliberately does NOT identify people or compare
# biometric templates. Recognition is disabled in this deployment profile.

face_histories = []
KNOWN_ENCODINGS = []

FPS_FOR_PIPE = 5
PIPE_WIDTH = 640
PIPE_HEIGHT = 360

_cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
_face_detector = cv2.CascadeClassifier(_cascade_path)
if _face_detector.empty():
    raise RuntimeError("OpenCV face-detection cascade could not be loaded.")


class VideoRecorder(threading.Thread):
    def __init__(self, filename, codec, fps, resolution, max_queue_size=100):
        super().__init__(daemon=True)
        self.filename = filename
        self.fps = fps
        self.resolution = resolution
        self.writer = cv2.VideoWriter(filename, codec, fps, resolution)
        self.queue = queue.Queue(max_queue_size)
        self.stopped = False

    def run(self):
        while not self.stopped or not self.queue.empty():
            try:
                frame = self.queue.get(timeout=1)
                self.writer.write(frame)
            except queue.Empty:
                continue
        self.writer.release()

    def write(self, frame):
        try:
            self.queue.put(frame, timeout=1)
        except queue.Full:
            # Drop a frame rather than blocking a request indefinitely.
            pass

    def stop(self):
        self.stopped = True


def load_known_encodings():
    # No biometric recognition in the free-hosting fallback.
    return []


def process_frame(frame, known_encodings=None, scale_factor=0.5):
    """Blur all detected faces; never claim a face is recognized/approved."""
    if frame is None or frame.size == 0:
        return frame

    height, width = frame.shape[:2]
    small = cv2.resize(frame, (0, 0), fx=scale_factor, fy=scale_factor)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    boxes = _face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24)
    )

    for sx, sy, sw, sh in boxes:
        x1 = max(0, int(sx / scale_factor))
        y1 = max(0, int(sy / scale_factor))
        x2 = min(width, int((sx + sw) / scale_factor))
        y2 = min(height, int((sy + sh) / scale_factor))
        if x2 <= x1 or y2 <= y1:
            continue

        region = frame[y1:y2, x1:x2]
        if region.size == 0:
            continue
        k = max(15, (min(region.shape[:2]) // 3) | 1)
        if k % 2 == 0:
            k += 1
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(region, (k, k), 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(
            frame, "FACE BLURRED - IDENTITY NOT VERIFIED",
            (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (0, 165, 255), 1, cv2.LINE_AA
        )
    return frame


def detect_friends_in_recording(recording_path, friend_encodings, frame_skip=30, tolerance=0.6):
    # Recognition intentionally unavailable in the lightweight deployment.
    # Returning no matches is safer than guessing a person's identity.
    return []


def _graceful_recorder_close(rec):
    if rec is not None:
        rec.stop()
        rec.join(timeout=10)
        time.sleep(0.1)


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("No local camera available.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("Privacy blur-only preview", process_frame(frame))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
