"""
api.py — FastAPI 推論後端
執行方式：uvicorn api:app --host 0.0.0.0 --port 8000 --reload

API 端點：
  POST /detect        — 上傳影像進行廢棄物偵測
  POST /detect/url    — 透過 URL 指定影像
  GET  /health        — 健康檢查
  GET  /model/info    — 模型資訊
  GET  /docs          — Swagger UI（自動生成）
"""

import os
import io
import time
import base64
import numpy as np
import cv2
from pathlib import Path
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from PIL import Image
from ultralytics import YOLO

from utils import get_category, get_suggested_action


# ══════════════════════════════════════════════════════════════════════════════
# 應用初始化
# ══════════════════════════════════════════════════════════════════════════════
app = FastAPI(
    title="非法廢棄物棄置辨識系統 API",
    description="基於 PyTorch YOLOv8 的廢棄物自動辨識 REST API",
    version="1.0.0",
    contact={"name": "劉政廷", "email": "B11323222@yuntech.edu.tw"}
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 模型載入（全域單例）──────────────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "models/best2.pt")
CONF_DEFAULT = float(os.getenv("CONF_THRESHOLD", "0.35"))

_model: Optional[YOLO] = None

def get_model() -> YOLO:
    global _model
    if _model is None:
        if os.path.exists(MODEL_PATH):
            _model = YOLO(MODEL_PATH)
        else:
            print(f"⚠️  找不到 {MODEL_PATH}，使用預訓練 COCO 模型")
            _model = YOLO("yolov8m.pt")
    return _model


# ══════════════════════════════════════════════════════════════════════════════
# 資料模型
# ══════════════════════════════════════════════════════════════════════════════
class DetectionBox(BaseModel):
    class_name: str
    category: str
    confidence: float
    bbox: list[float]   # [x1, y1, x2, y2]

class DetectionResponse(BaseModel):
    timestamp: str
    model_version: str
    inference_ms: float
    image_size: list[int]
    location: dict
    illegal_dump_detected: bool
    total_detections: int
    detections: list[DetectionBox]
    suggested_action: str
    annotated_image_b64: Optional[str] = None

class URLDetectRequest(BaseModel):
    image_url: str
    lat: float = 0.0
    lng: float = 0.0
    location_name: str = ""
    conf: float = CONF_DEFAULT
    return_image: bool = False


# ══════════════════════════════════════════════════════════════════════════════
# 工具函式（get_category / get_suggested_action 由 utils.py 提供）
# ══════════════════════════════════════════════════════════════════════════════

def run_inference(model: YOLO, image_bgr: np.ndarray,
                  conf: float, return_annotated: bool = False) -> dict:
    """執行模型推論"""
    t0 = time.perf_counter()
    results = model(image_bgr, conf=conf, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    detections = []
    for box in results.boxes:
        cls_name = results.names[int(box.cls)]
        category = get_category(cls_name)
        if category == "未分類":
            continue  # 過濾非廢棄物 COCO 類別（person、car 等）
        detections.append({
            "class_name": cls_name,
            "category": category,
            "confidence": round(float(box.conf), 4),
            "bbox": [round(v, 1) for v in box.xyxy[0].tolist()]
        })

    annotated_b64 = None
    if return_annotated:
        annotated_bgr = results.plot()
        _, buf = cv2.imencode(".jpg", annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        annotated_b64 = base64.b64encode(buf).decode()

    return {
        "inference_ms": round(elapsed_ms, 2),
        "image_size": [image_bgr.shape[1], image_bgr.shape[0]],
        "detections": detections,
        "annotated_b64": annotated_b64,
    }


# ══════════════════════════════════════════════════════════════════════════════
# API 端點
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/health")
def health_check():
    """健康檢查"""
    model = get_model()
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/model/info")
def model_info():
    """模型詳細資訊"""
    model = get_model()
    return {
        "model_path": MODEL_PATH,
        "model_type": type(model).__name__,
        "num_classes": len(model.names),
        "class_names": model.names,
        "input_size": 640,
        "framework": "PyTorch + Ultralytics YOLOv8",
    }


@app.post("/detect", response_model=DetectionResponse)
async def detect_from_upload(
    file: UploadFile = File(..., description="影像檔案 (JPG/PNG/WEBP)"),
    lat:  float = Query(0.0, description="緯度"),
    lng:  float = Query(0.0, description="經度"),
    location_name: str = Query("", description="地點名稱"),
    conf: float = Query(CONF_DEFAULT, ge=0.1, le=0.9, description="信心度門檻"),
    return_image: bool = Query(False, description="是否回傳標注後影像（base64）"),
):
    """上傳影像進行廢棄物偵測"""
    # 驗證檔案類型
    if file.content_type not in ("image/jpeg", "image/png", "image/webp", "image/jpg"):
        raise HTTPException(400, f"不支援的檔案格式：{file.content_type}")

    # 讀取影像
    try:
        raw = await file.read()
        nparr = np.frombuffer(raw, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("無法解碼影像")
    except Exception as e:
        raise HTTPException(422, f"影像讀取失敗：{e}")

    model = get_model()
    result = run_inference(model, img_bgr, conf, return_image)

    return DetectionResponse(
        timestamp=datetime.now().isoformat(),
        model_version=Path(MODEL_PATH).stem,
        inference_ms=result["inference_ms"],
        image_size=result["image_size"],
        location={"lat": lat, "lng": lng, "name": location_name,
                  "google_maps": f"https://maps.google.com/?q={lat},{lng}" if lat or lng else ""},
        illegal_dump_detected=len(result["detections"]) > 0,
        total_detections=len(result["detections"]),
        detections=[DetectionBox(**d) for d in result["detections"]],
        suggested_action=get_suggested_action(len(result["detections"])),
        annotated_image_b64=result["annotated_b64"],
    )


@app.post("/detect/url", response_model=DetectionResponse)
async def detect_from_url(req: URLDetectRequest):
    """透過影像 URL 進行廢棄物偵測"""
    import requests as req_lib
    try:
        resp = req_lib.get(req.image_url, timeout=10)
        resp.raise_for_status()
        nparr = np.frombuffer(resp.content, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("URL 影像解碼失敗")
    except Exception as e:
        raise HTTPException(422, f"無法從 URL 取得影像：{e}")

    model = get_model()
    result = run_inference(model, img_bgr, req.conf, req.return_image)

    return DetectionResponse(
        timestamp=datetime.now().isoformat(),
        model_version=Path(MODEL_PATH).stem,
        inference_ms=result["inference_ms"],
        image_size=result["image_size"],
        location={"lat": req.lat, "lng": req.lng, "name": req.location_name,
                  "source_url": req.image_url},
        illegal_dump_detected=len(result["detections"]) > 0,
        total_detections=len(result["detections"]),
        detections=[DetectionBox(**d) for d in result["detections"]],
        suggested_action=get_suggested_action(len(result["detections"])),
        annotated_image_b64=result["annotated_b64"],
    )


# ══════════════════════════════════════════════════════════════════════════════
# 批次推論端點
# ══════════════════════════════════════════════════════════════════════════════
@app.post("/detect/batch")
async def detect_batch(
    files: list[UploadFile] = File(...),
    conf: float = Query(CONF_DEFAULT, ge=0.1, le=0.9),
):
    """批次處理多張影像（最多 20 張）"""
    if len(files) > 20:
        raise HTTPException(400, "批次處理最多 20 張影像")

    model = get_model()
    batch_results = []

    for f in files:
        raw = await f.read()
        nparr = np.frombuffer(raw, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            batch_results.append({"filename": f.filename, "error": "decode_failed"})
            continue
        result = run_inference(model, img_bgr, conf, False)
        batch_results.append({
            "filename": f.filename,
            "inference_ms": result["inference_ms"],
            "total_detections": len(result["detections"]),
            "illegal_dump": len(result["detections"]) > 0,
            "detections": result["detections"],
        })

    summary = {
        "total_images": len(files),
        "images_with_waste": sum(1 for r in batch_results if r.get("illegal_dump")),
        "total_items_detected": sum(r.get("total_detections", 0) for r in batch_results),
        "results": batch_results
    }
    return JSONResponse(content=summary)


# ══════════════════════════════════════════════════════════════════════════════
# 啟動
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import uvicorn
    print("🚀 啟動 FastAPI 後端...")
    print("   Swagger UI：http://localhost:8000/docs")
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
