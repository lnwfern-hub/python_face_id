import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # --- storage ---
    db_path: str = os.getenv("DB_PATH", "./data/hrms_face.db")
    snapshot_dir: str = os.getenv("SNAPSHOT_DIR", "./data/snapshots")
    enc_key: str = os.getenv("FACE_ENC_KEY", "")  # Fernet key สำหรับเข้ารหัส embedding

    # --- models ---
    insightface_model: str = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")
    use_gpu: bool = os.getenv("USE_GPU", "1") == "1"
    antispoof_model: str = os.getenv("ANTISPOOF_MODEL", "./models/minifasnet.onnx")

    # --- liveness mode ---
    # front  = มองตรงอย่างเดียว (ง่าย แต่กันรูปถ่าย/จอได้แค่จาก anti-spoof model)
    # active = สุ่มท่า กะพริบตา/หันซ้าย/หันขวา (ปลอดภัยกว่า)
    liveness_mode: str = os.getenv("LIVENESS_MODE", "front")
    front_min_frames: int = int(os.getenv("FRONT_MIN_FRAMES", "6"))

    # --- challenge ---
    challenge_ttl_sec: int = int(os.getenv("CHALLENGE_TTL_SEC", "40"))
    min_frames: int = int(os.getenv("MIN_FRAMES", "15"))
    max_frames: int = int(os.getenv("MAX_FRAMES", "80"))

    # --- liveness thresholds (ต้องจูนกับกล้องจริง) ---
    yaw_turn_deg: float = float(os.getenv("YAW_TURN_DEG", "15"))
    yaw_front_deg: float = float(os.getenv("YAW_FRONT_DEG", "12"))
    # ทิศของค่า yaw จาก InsightFace เมื่อผู้ใช้หันไปทาง "ซ้ายของตัวเอง"
    # ใช้ /debug/pose ทดสอบแล้วสลับเป็น 1 หรือ -1 ให้ถูก
    yaw_left_sign: int = int(os.getenv("YAW_LEFT_SIGN", "-1"))
    blink_ratio: float = float(os.getenv("BLINK_RATIO", "0.75"))  # EAR ต่ำกว่า baseline*ratio = หลับตา

    # --- matching ---
    match_threshold: float = float(os.getenv("MATCH_THRESHOLD", "0.45"))
    same_person_threshold: float = float(os.getenv("SAME_PERSON_THRESHOLD", "0.30"))
    antispoof_threshold: float = float(os.getenv("ANTISPOOF_THRESHOLD", "0.80"))
    min_face_px: int = int(os.getenv("MIN_FACE_PX", "100"))
    min_det_score: float = float(os.getenv("MIN_DET_SCORE", "0.60"))


settings = Settings()
