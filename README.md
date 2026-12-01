# HRMS Face Attendance (FastAPI + InsightFace + MediaPipe)

## โครงสร้าง
```
app/
  main.py          FastAPI routes: /api/challenge, /api/verify, /api/enroll
  liveness.py      สุ่มท่า + nonce (ใช้ครั้งเดียว) และตรวจ liveness ซ้ำฝั่ง server
  face_service.py  InsightFace: detection, pose (yaw), EAR, ArcFace embedding
  antispoof.py     MiniFASNet ONNX (passive anti-spoof)
  storage.py       SQLite: embedding เข้ารหัสด้วย Fernet + audit log + snapshot
static/index.html  หน้าเว็บ webcam + MediaPipe (นำทางผู้ใช้เท่านั้น)
```

## รัน
```bash
pip install -r requirements.txt
export FACE_ENC_KEY=$(python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())")
# วาง MiniFASNet ที่ export เป็น ONNX ไว้ที่ models/minifasnet.onnx
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```
เปิด `https://<host>:8000/` (กล้องใน browser ต้องใช้ HTTPS หรือ localhost)

## ลงทะเบียนพนักงาน (ฝั่ง HR)
```bash
curl -F employee_id=E001 -F images=@front.jpg -F images=@left15.jpg -F images=@right15.jpg \
     -F images=@front_dim.jpg http://localhost:8000/api/enroll
```

## สิ่งที่ต้องจูนก่อนใช้งานจริง
1. YAW_LEFT_SIGN: รันด้วย `ENABLE_DEBUG=1` แล้วส่งภาพที่หันไปทางซ้ายของตัวเองเข้า
   `/api/debug/pose` ถ้า yaw ออกมาเป็นบวก ให้ตั้ง `YAW_LEFT_SIGN=1` ถ้าลบให้ `-1`
2. MATCH_THRESHOLD: เก็บคู่ "คนเดียวกัน" และ "ต่างคน" จากพนักงานจริง แล้วเลือกค่าที่ FAR ต่ำพอ
   (เริ่มที่ 0.45 กับ buffalo_l)
3. ANTISPOOF_THRESHOLD: ทดสอบกับรูปพิมพ์ จอมือถือ จอ notebook และวิดีโอ replay
4. BLINK_RATIO / YAW_TURN_DEG: ทดสอบกับกล้องและแสงในหน้างาน

## ก่อนขึ้น production
- ChallengeStore อยู่ใน memory → ใช้ `--workers 1` หรือย้ายไป Redis ถ้าจะ scale
- ใส่ auth ให้ /api/enroll และ DELETE /api/enroll (ตอนนี้เปิดโล่ง)
- ผูก /api/challenge กับ session ของพนักงานที่ login แล้ว + rate limit
- License: pretrained model ของ InsightFace (buffalo_l) ใช้เชิงพาณิชย์ไม่ได้ถ้าไม่มี license
- PDPA: ขอความยินยอมเก็บข้อมูลชีวภาพ และกำหนดระยะเวลาเก็บ snapshot
