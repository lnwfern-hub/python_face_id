from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from .config import settings


@dataclass
class FrameInfo:
    face_count: int
    det_score: float = 0.0
    face_px: int = 0
    yaw: float = 0.0
    pitch: float = 0.0
    ear: float = 0.0
    embedding: Optional[np.ndarray] = None   # normed 512-d
    bbox: Optional[np.ndarray] = None
    image: Optional[np.ndarray] = None       # เก็บไว้ทำ snapshot / anti-spoof


def _eye_aspect_ratio(pts: np.ndarray) -> float:
    # pts: 6 จุดของตาแต่ละข้าง (รูปแบบ 68 landmarks)
    a = np.linalg.norm(pts[1] - pts[5])
    b = np.linalg.norm(pts[2] - pts[4])
    c = np.linalg.norm(pts[0] - pts[3])
    return float((a + b) / (2.0 * c + 1e-6))


class FaceService:
    def __init__(self) -> None:
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if settings.use_gpu else ["CPUExecutionProvider"])
        # ใช้เฉพาะ module ที่จำเป็น: detection + 68 landmarks (ได้ pose) + recognition
        self.app = FaceAnalysis(
            name=settings.insightface_model,
            providers=providers,
            allowed_modules=["detection", "landmark_3d_68", "recognition"],
        )
        self.app.prepare(ctx_id=0 if settings.use_gpu else -1, det_size=(640, 640))

    @staticmethod
    def decode(data: bytes) -> Optional[np.ndarray]:
        arr = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def analyze(self, img: np.ndarray) -> FrameInfo:
        faces = self.app.get(img)
        if not faces:
            return FrameInfo(face_count=0)

        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        x1, y1, x2, y2 = face.bbox
        lm = face.landmark_3d_68[:, :2]
        ear = (_eye_aspect_ratio(lm[36:42]) + _eye_aspect_ratio(lm[42:48])) / 2.0
        pitch, yaw, _roll = face.pose  # InsightFace ใส่ pose มาจาก landmark_3d_68

        return FrameInfo(
            face_count=len(faces),
            det_score=float(face.det_score),
            face_px=int(min(x2 - x1, y2 - y1)),
            yaw=float(yaw),
            pitch=float(pitch),
            ear=float(ear),
            embedding=face.normed_embedding.astype(np.float32),
            bbox=face.bbox.astype(np.float32),
            image=img,
        )


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
