import logging
import os
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .antispoof import AntiSpoof
from .config import settings
from .face_service import FaceService, FrameInfo, cosine
from .liveness import ChallengeStore, verify_liveness
from .storage import Storage

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("hrms-face")

app = FastAPI(title="HRMS Face Attendance")
faces = FaceService()
spoof = AntiSpoof()
store = Storage()
challenges = ChallengeStore()

STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")
MAX_IMAGE_BYTES = 400_000  # ต่อเฟรม


# ------------------------------------------------------------------ helpers
async def _read_images(files: List[UploadFile]) -> List[np.ndarray]:
    imgs = []
    for f in files:
        data = await f.read()
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "frame too large")
        img = FaceService.decode(data)
        if img is None:
            raise HTTPException(400, "invalid image")
        imgs.append(img)
    return imgs


def _analyze_all(imgs: List[np.ndarray]) -> List[FrameInfo]:
    return [faces.analyze(i) for i in imgs]


def _probe_embedding(frontal: List[FrameInfo], k: int = 3) -> np.ndarray:
    best = sorted(frontal, key=lambda f: f.det_score, reverse=True)[:k]
    v = np.mean([f.embedding for f in best], axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


# ------------------------------------------------------------------ routes
@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/enroll")
def enroll_page():
    return FileResponse(os.path.join(STATIC_DIR, "enroll.html"))


class ChallengeIn(BaseModel):
    employee_id: str


@app.post("/api/challenge")
def create_challenge(body: ChallengeIn):
    if not store.get_templates(body.employee_id):
        raise HTTPException(404, "employee not enrolled")
    ch = challenges.create(body.employee_id)
    return {"challenge_id": ch.challenge_id, "steps": ch.steps, "mode": settings.liveness_mode,
            "expires_in": settings.challenge_ttl_sec}


@app.post("/api/verify")
async def verify(request: Request,
                 challenge_id: str = Form(...),
                 employee_id: str = Form(...),
                 frames: List[UploadFile] = File(...)):
    ch = challenges.consume(challenge_id)
    if ch is None or ch.expired:
        raise HTTPException(400, "challenge invalid or expired")
    if ch.employee_id != employee_id:
        raise HTTPException(400, "challenge does not belong to this employee")
    min_needed = settings.min_frames if ch.steps else settings.front_min_frames
    if not (min_needed <= len(frames) <= settings.max_frames):
        raise HTTPException(400, f"need {min_needed}-{settings.max_frames} frames")

    imgs = await _read_images(frames)
    infos = await run_in_threadpool(_analyze_all, imgs)

    live = verify_liveness(infos, ch.steps)
    match_score: Optional[float] = None
    spoof_score: Optional[float] = None
    passed, reason = live.passed, live.reason

    if passed:
        top = sorted(live.frontal, key=lambda f: f.det_score, reverse=True)[:3]
        scores = [s for s in (spoof.real_score(f.image, f.bbox) for f in top) if s is not None]
        if scores:
            spoof_score = float(np.mean(scores))
            if spoof_score < settings.antispoof_threshold:
                passed, reason = False, "spoof_suspected"

    if passed:
        templates = store.get_templates(employee_id)
        probe = _probe_embedding(live.frontal)
        match_score = max(cosine(probe, t) for t in templates)
        if match_score < settings.match_threshold:
            passed, reason = False, "face_mismatch"

    snapshot = None
    if live.frontal:
        best = max(live.frontal, key=lambda f: f.det_score)
        snapshot = store.save_snapshot(employee_id, best.image)

    log_id = store.log_attempt(employee_id, passed, reason, match_score, spoof_score,
                               live.completed_steps, snapshot,
                               request.client.host if request.client else None)
    log.info("verify emp=%s passed=%s reason=%s match=%s spoof=%s steps=%s done=%s",
             employee_id, passed, reason, match_score, spoof_score, ch.steps, live.completed_steps)
    if live.stats:
        log.info("liveness stats: %s", live.stats)

    return {
        "passed": passed,
        "reason": reason,
        "match_score": round(match_score, 4) if match_score is not None else None,
        "antispoof_enabled": spoof.enabled,
        "log_id": log_id,
        **({"debug": {"steps": ch.steps, "done": live.completed_steps, **live.stats}}
           if os.getenv("ENABLE_DEBUG", "0") == "1" else {}),
    }


# ---- enrollment: ต้องเรียกจากหน้า HR/admin ที่มี auth เท่านั้น (ใส่ dependency auth ของระบบคุณ)
@app.post("/api/enroll")
async def enroll(employee_id: str = Form(...), images: List[UploadFile] = File(...)):
    if len(images) < 3:
        raise HTTPException(400, "ต้องใช้อย่างน้อย 3 ภาพ (หน้าตรง/เอียงเล็กน้อย/แสงต่างกัน)")
    imgs = await _read_images(images)
    infos = await run_in_threadpool(_analyze_all, imgs)

    embeddings, rejected = [], []
    poses = [{"index": i, "yaw": round(f.yaw, 1)} for i, f in enumerate(infos) if f.face_count]
    for i, f in enumerate(infos):
        if f.face_count != 1:
            rejected.append({"index": i, "reason": "need exactly one face"})
        elif f.det_score < 0.7 or f.face_px < 140:
            rejected.append({"index": i, "reason": "low quality / face too small"})
        elif abs(f.yaw) > 35:
            rejected.append({"index": i, "reason": "face turned too much"})
        else:
            embeddings.append(f.embedding)

    if len(embeddings) < 3:
        raise HTTPException(400, {"message": "usable images < 3", "rejected": rejected})

    # ภาพทั้งหมดต้องเป็นคนเดียวกัน
    center = np.mean(embeddings, axis=0)
    if min(cosine(center, e) for e in embeddings) < 0.4:
        raise HTTPException(400, "images look like different people")

    store.add_templates(employee_id, embeddings)
    return {"employee_id": employee_id, "templates_added": len(embeddings),
            "rejected": rejected, "poses": poses}


@app.delete("/api/enroll/{employee_id}")
def delete_enrollment(employee_id: str):
    # ใช้ตอนพนักงานถอนความยินยอม / ลาออก (PDPA)
    return {"deleted": store.delete_templates(employee_id)}


# ---- ใช้ตอนจูน YAW_LEFT_SIGN / threshold เท่านั้น ปิดใน production
if os.getenv("ENABLE_DEBUG", "0") == "1":
    @app.post("/api/debug/pose")
    async def debug_pose(image: UploadFile = File(...)):
        img = (await _read_images([image]))[0]
        f = await run_in_threadpool(faces.analyze, img)
        return {"faces": f.face_count, "yaw": f.yaw, "pitch": f.pitch, "ear": f.ear,
                "det_score": f.det_score, "face_px": f.face_px}
