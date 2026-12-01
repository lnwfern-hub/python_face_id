import secrets
import statistics
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import settings
from .face_service import FrameInfo, cosine

ALL_STEPS = ["blink", "turn_left", "turn_right"]


# ---------------------------------------------------------------- challenge store
@dataclass
class Challenge:
    challenge_id: str
    employee_id: str
    steps: List[str]
    created_at: float = field(default_factory=time.time)

    @property
    def expired(self) -> bool:
        return time.time() - self.created_at > settings.challenge_ttl_sec


class ChallengeStore:
    """เก็บใน memory — ถ้ารันหลาย worker/หลายเครื่อง ให้ย้ายไป Redis (SET + EX)"""

    def __init__(self) -> None:
        self._items: Dict[str, Challenge] = {}

    def create(self, employee_id: str) -> Challenge:
        self._purge()
        steps: List[str] = []
        if settings.liveness_mode == "active":
            steps = ALL_STEPS[:]
            secrets.SystemRandom().shuffle(steps)
        ch = Challenge(secrets.token_urlsafe(24), employee_id, steps)
        self._items[ch.challenge_id] = ch
        return ch

    def consume(self, challenge_id: str) -> Optional[Challenge]:
        # ใช้ได้ครั้งเดียว: ดึงออกทันที กัน replay
        return self._items.pop(challenge_id, None)

    def _purge(self) -> None:
        for k in [k for k, v in self._items.items() if v.expired]:
            self._items.pop(k, None)


# ---------------------------------------------------------------- verification
@dataclass
class LivenessResult:
    passed: bool
    reason: str
    completed_steps: List[str] = field(default_factory=list)
    frontal: List[FrameInfo] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _direction(f: FrameInfo) -> str:
    signed = f.yaw * settings.yaw_left_sign
    if signed >= settings.yaw_turn_deg:
        return "left"
    if signed <= -settings.yaw_turn_deg:
        return "right"
    if abs(f.yaw) <= settings.yaw_front_deg:
        return "front"
    return "between"


def verify_liveness(frames: List[FrameInfo], steps: List[str]) -> LivenessResult:
    if any(f.face_count > 1 for f in frames):
        return LivenessResult(False, "multiple_faces")

    valid = [f for f in frames
             if f.face_count == 1 and f.det_score >= settings.min_det_score
             and f.face_px >= settings.min_face_px]
    min_needed = settings.min_frames if steps else settings.front_min_frames
    if len(valid) < max(min_needed, int(len(frames) * 0.7)):
        return LivenessResult(False, "face_not_visible_enough")

    frontal = [f for f in valid if _direction(f) == "front"]
    if len(frontal) < 3:
        return LivenessResult(False, "no_frontal_face")

    # ทุกเฟรมต้องเป็นคนเดียวกับหน้าตรงที่ดีที่สุด (กันสลับคน/สลับรูปกลางทาง)
    anchor = max(frontal, key=lambda f: f.det_score)
    for f in valid:
        if cosine(anchor.embedding, f.embedding) < settings.same_person_threshold:
            return LivenessResult(False, "identity_changed_during_challenge")

    baseline = statistics.median(f.ear for f in frontal)
    closed_t, open_t = baseline * settings.blink_ratio, baseline * 0.85
    stats = {
        "frames": len(frames), "valid": len(valid),
        "yaw_min": round(min(f.yaw for f in valid), 1), "yaw_max": round(max(f.yaw for f in valid), 1),
        "ear_baseline": round(baseline, 3), "ear_min": round(min(f.ear for f in valid), 3),
        "ear_closed_threshold": round(closed_t, 3),
        "yaw_sequence": [round(f.yaw) for f in valid],
    }

    done: List[str] = []
    idx, saw_closed = 0, False
    for f in valid:
        if idx >= len(steps):
            break
        step = steps[idx]
        d = _direction(f)
        if step == "blink":
            if d not in ("front", "between"):
                continue
            if f.ear < closed_t:
                saw_closed = True
            elif saw_closed and f.ear > open_t:
                done.append(step); idx += 1; saw_closed = False
        elif step == "turn_left" and d == "left":
            done.append(step); idx += 1
        elif step == "turn_right" and d == "right":
            done.append(step); idx += 1

    if idx < len(steps):
        return LivenessResult(False, f"step_not_completed:{steps[idx]}", done, frontal, stats)
    return LivenessResult(True, "ok", done, frontal, stats)
