import json
import os
import sqlite3
import time
from typing import List, Optional

import cv2
import numpy as np
from cryptography.fernet import Fernet

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS face_templates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id TEXT NOT NULL,
    embedding_enc BLOB NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_tpl_emp ON face_templates(employee_id);

CREATE TABLE IF NOT EXISTS attendance_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id TEXT NOT NULL,
    ts REAL NOT NULL,
    passed INTEGER NOT NULL,
    reason TEXT,
    match_score REAL,
    spoof_score REAL,
    steps TEXT,
    snapshot_path TEXT,
    client_ip TEXT
);
CREATE INDEX IF NOT EXISTS ix_log_emp_ts ON attendance_logs(employee_id, ts);
"""


class Storage:
    def __init__(self) -> None:
        if not settings.enc_key:
            raise RuntimeError("ต้องตั้ง FACE_ENC_KEY (Fernet key) ก่อนรัน")
        self.fernet = Fernet(settings.enc_key.encode())
        os.makedirs(os.path.dirname(settings.db_path) or ".", exist_ok=True)
        os.makedirs(settings.snapshot_dir, exist_ok=True)
        self.conn = sqlite3.connect(settings.db_path, check_same_thread=False)
        self.conn.executescript(SCHEMA)

    # ---------- templates
    def add_templates(self, employee_id: str, embeddings: List[np.ndarray]) -> None:
        now = time.time()
        rows = [(employee_id, self.fernet.encrypt(e.astype(np.float32).tobytes()), now) for e in embeddings]
        self.conn.executemany(
            "INSERT INTO face_templates(employee_id, embedding_enc, created_at) VALUES (?,?,?)", rows)
        self.conn.commit()

    def get_templates(self, employee_id: str) -> List[np.ndarray]:
        cur = self.conn.execute(
            "SELECT embedding_enc FROM face_templates WHERE employee_id=?", (employee_id,))
        return [np.frombuffer(self.fernet.decrypt(r[0]), dtype=np.float32) for r in cur.fetchall()]

    def delete_templates(self, employee_id: str) -> int:
        cur = self.conn.execute("DELETE FROM face_templates WHERE employee_id=?", (employee_id,))
        self.conn.commit()
        return cur.rowcount

    # ---------- audit
    def save_snapshot(self, employee_id: str, img: np.ndarray) -> str:
        path = os.path.join(settings.snapshot_dir, f"{employee_id}_{int(time.time() * 1000)}.jpg")
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return path

    def log_attempt(self, employee_id: str, passed: bool, reason: str,
                    match_score: Optional[float], spoof_score: Optional[float],
                    steps: List[str], snapshot_path: Optional[str], client_ip: Optional[str]) -> int:
        cur = self.conn.execute(
            """INSERT INTO attendance_logs
               (employee_id, ts, passed, reason, match_score, spoof_score, steps, snapshot_path, client_ip)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (employee_id, time.time(), int(passed), reason, match_score, spoof_score,
             json.dumps(steps), snapshot_path, client_ip))
        self.conn.commit()
        return cur.lastrowid
