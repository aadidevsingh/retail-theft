"""Video input + YOLOv8-pose person tracking (ultralytics is imported lazily)."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .monitor import Detection


class FrameSource:
    """Yields (index, time_s, frame) at roughly `target_fps` from a file, webcam id, or RTSP URL."""

    def __init__(self, source, target_fps: float = 10.0):
        src = int(source) if str(source).isdigit() else str(source)
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise IOError(f"Cannot open video source: {source}")
        src_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or math.isnan(src_fps) or src_fps <= 1:
            src_fps = 30.0
        self.step = max(1, round(src_fps / target_fps))
        self.fps = src_fps / self.step  # effective processing fps
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def __iter__(self):
        i = k = 0
        while self.cap.grab():
            if i % self.step == 0:
                ok, frame = self.cap.retrieve()
                if not ok:
                    break
                yield k, k / self.fps, frame
                k += 1
            i += 1
        self.cap.release()


class PoseTracker:
    """YOLOv8-pose + ByteTrack. Returns one Detection per tracked person per frame."""

    def __init__(self, weights: str = "yolov8n-pose.pt", imgsz: int = 640,
                 conf: float = 0.4, device: str | None = None):
        self.weights, self.imgsz, self.conf, self.device = weights, imgsz, conf, device
        self.tracker = "bytetrack.yaml"
        self.reset()

    def enable_continuity(self):
        """Allow weak matches to extend tracks, while requiring 0.4 for admission."""
        self.tracker = str(Path(__file__).with_name("continuity.yaml").resolve())
        self.conf = 0.1

    def reset(self):
        """Fresh tracker state (call between unrelated videos)."""
        from ultralytics import YOLO  # lazy import
        self.model = YOLO(self.weights)

    def update(self, frame: np.ndarray) -> list[Detection]:
        r = self.model.track(frame, persist=True, tracker=self.tracker, imgsz=self.imgsz,
                             conf=self.conf, device=self.device, verbose=False)[0]
        if r.boxes is None or r.boxes.id is None or r.keypoints is None:
            return []
        ids = r.boxes.id.int().cpu().tolist()
        boxes = r.boxes.xyxy.cpu().numpy()
        kpts = r.keypoints.data.cpu().numpy()  # (N,17,3)
        return [Detection(int(i), tuple(map(float, b)), k) for i, b, k in zip(ids, boxes, kpts)]
