"""
Passive anti-spoofing ด้วย MiniFASNet (จาก Silent-Face-Anti-Spoofing) ที่แปลงเป็น ONNX แล้ว

หมายเหตุสำคัญ:
- preprocessing ต้องตรงกับตอน export model: repo ต้นฉบับใช้ภาพ BGR ขนาด 80x80,
  crop รอบหน้าด้วย scale 2.7 และ "ไม่หาร 255" — ถ้า export เองแบบอื่นให้แก้ _preprocess
- output 3 class, index 1 = ใบหน้าจริง
- ถ้าไม่มีไฟล์ model ระบบจะข้ามขั้นนี้ (คืน None) ห้ามใช้ production แบบนั้น
"""
import logging
import os
from typing import Optional

import cv2
import numpy as np

from .config import settings

log = logging.getLogger("antispoof")

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


class AntiSpoof:
    def __init__(self, model_path: str = settings.antispoof_model, scale: float = 2.7, size: int = 80):
        self.scale, self.size = scale, size
        self.session = None
        if ort and os.path.exists(model_path):
            self.session = ort.InferenceSession(model_path, providers=ort.get_available_providers())
            self.input_name = self.session.get_inputs()[0].name
            log.info("anti-spoof model loaded: %s", model_path)
        else:
            log.warning("anti-spoof model not found (%s) — SKIPPED. ห้ามใช้ production แบบนี้", model_path)

    @property
    def enabled(self) -> bool:
        return self.session is not None

    def _crop(self, img: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        s = min((h - 1) / bh, (w - 1) / bw, self.scale)
        cx, cy = x1 + bw / 2, y1 + bh / 2
        nw, nh = bw * s, bh * s
        l, t = int(max(0, cx - nw / 2)), int(max(0, cy - nh / 2))
        r, b = int(min(w - 1, cx + nw / 2)), int(min(h - 1, cy + nh / 2))
        return img[t:b + 1, l:r + 1]

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        x = cv2.resize(crop, (self.size, self.size)).astype(np.float32)  # BGR, ไม่หาร 255
        return np.transpose(x, (2, 0, 1))[None]

    def real_score(self, img: np.ndarray, bbox: np.ndarray) -> Optional[float]:
        if not self.enabled:
            return None
        logits = self.session.run(None, {self.input_name: self._preprocess(self._crop(img, bbox))})[0][0]
        e = np.exp(logits - logits.max())
        return float((e / e.sum())[1])
