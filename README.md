# 🗑️ 非法廢棄物棄置辨識系統

> 基於 PyTorch + YOLOv8 的台灣非法廢棄物自動辨識系統  
> 類神經網路與深度學習 — 期末專案 | 指導教授：黃登揚教授

---

## 系統架構

```
illegal_waste_detection/
├── app.py                    # Streamlit Demo 主介面（使用者介面）
├── api.py                    # FastAPI REST API 後端
├── train.py                  # 模型訓練腳本
├── evaluate.py               # 評估與視覺化
├── detect.py                 # 推論 CLI 工具
├── requirements.txt          # 相依套件
├── scripts/
│   └── collect_data.py       # 資料蒐集（Street View + 環保署）
├── data/
│   ├── taco.yaml             # TACO 資料集設定（自動產生）
│   ├── taiwan.yaml           # 台灣資料集設定（自動產生）
│   ├── taco/                 # TACO 資料集（下載後放置）
│   └── taiwan/               # 台灣本土資料集
├── models/
│   ├── waste_detector.pt     # 最終部署模型（訓練後產生）
│   └── taco_baseline.pt      # Baseline 模型（訓練後產生）
└── results/
    ├── training_results.csv  # 訓練 Log
    ├── metrics_dashboard.png # 效能儀表板
    └── detections/           # 推論結果影像
```

---

## 快速開始

### 1. 安裝環境

```bash
# 建議使用 Python 3.10+
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> GPU 加速（NVIDIA）：先安裝對應版本 CUDA，然後執行  
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`

> 無 GPU 可使用 Google Colab（免費 T4 GPU）或 Colab Pro（A100）

---

### 2. 資料準備

#### 方案 A：使用 Roboflow 下載 TACO（推薦）

1. 至 https://app.roboflow.com 建立帳號
2. 搜尋 "TACO Dataset" 並匯出為 **YOLOv8 格式**
3. 將下載的資料夾放置於 `data/taco/`

```bash
# 或使用 Roboflow Python SDK
pip install roboflow
python -c "
import roboflow
rf = roboflow.Roboflow(api_key='YOUR_ROBOFLOW_KEY')
project = rf.workspace('taco-trash').project('taco-dataset')
project.version(1).download('yolov8', location='data/taco')
"
```

#### 方案 B：爬取台灣本土資料

```bash
# 需要 Google Street View API Key
# 申請：https://console.cloud.google.com/apis/library/streetviewpublish.googleapis.com

python scripts/collect_data.py \
    --gsv-key YOUR_GOOGLE_API_KEY \
    --max-images 500 \
    --output-dir data/taiwan/raw
```

#### 自動建立 Dataset YAML

```bash
python train.py --create-yamls
```

---

### 3. 標注影像

爬取的街景影像需要手動標注廢棄物框：

**方法 1：LabelImg（本機）**
```bash
pip install labelImg
labelImg data/taiwan/images/train data/taiwan/labels.txt
# 選擇 YOLO 格式儲存
```

**方法 2：Roboflow（線上，推薦）**
1. 上傳影像至 https://app.roboflow.com
2. 使用網頁介面進行標注（支援 AI 自動建議框）
3. 匯出 YOLOv8 格式

**廢棄物類別清單：**
- 民生垃圾：塑膠瓶、紙箱、杯子、吸管、保麗龍等
- 營建廢料：磚瓦、水泥塊、石棉板等
- 大型廢棄物：輪胎、舊家電、沙發等
- 有害廢棄物：電池、化學桶、廢電子產品等

---

### 4. 訓練模型

#### Step 1：Baseline（TACO 資料集）

```bash
python train.py --mode baseline --device auto
# 約 60 epochs，A100 需 30 分鐘，T4 需 2 小時
```

#### Step 2：Fine-tuning（台灣場景）

```bash
python train.py --mode finetune --device auto
# 接續 baseline 權重，約 40 epochs
```

#### Step 3（可選）：聯合訓練

```bash
python train.py --mode full --device auto
```

> **Google Colab 使用方式：**
> ```python
> !git clone https://github.com/YOUR/illegal_waste_detection
> %cd illegal_waste_detection
> !pip install -r requirements.txt
> !python train.py --mode baseline --device 0
> # 訓練完成後下載 models/waste_detector.pt
> from google.colab import files
> files.download('models/waste_detector.pt')
> ```

---

### 5. 評估模型

```bash
python evaluate.py \
    --model models/waste_detector.pt \
    --data data/taiwan.yaml \
    --gradcam
```

輸出：
- `results/metrics_dashboard.png` — 效能儀表板圖
- `results/eval_waste_detector.json` — 詳細評估數據
- `results/gradcam/` — Grad-CAM 熱力圖

---

### 6. 啟動系統

#### Streamlit Demo 介面

```bash
streamlit run app.py
# 開啟瀏覽器：http://localhost:8501
```

#### FastAPI 後端

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
# API 文件：http://localhost:8000/docs
```

#### CLI 推論工具

```bash
# 單張影像
python detect.py --source image.jpg --conf 0.35

# 整個目錄批次處理
python detect.py --source data/taiwan/images/test/ --save-txt

# URL 影像
python detect.py --source "https://example.com/dump_site.jpg"
```

---

## API 使用範例

```bash
# 健康檢查
curl http://localhost:8000/health

# 上傳影像偵測
curl -X POST "http://localhost:8000/detect?lat=23.6978&lng=120.9605" \
     -F "file=@test_image.jpg"

# URL 影像偵測
curl -X POST http://localhost:8000/detect/url \
     -H "Content-Type: application/json" \
     -d '{"image_url":"https://example.com/img.jpg","lat":23.6978,"lng":120.9605}'
```

---

## 辨識類別

| 類別 | 包含廢棄物種類 |
|------|--------------|
| 民生垃圾 | 塑膠瓶、紙杯、吸管、保麗龍、塑膠袋等 |
| 營建廢料 | 磚塊、水泥碎片、石棉板等 |
| 大型廢棄物 | 廢輪胎、廢家電、沙發、床墊等 |
| 有害廢棄物 | 電池、化學桶、廢電子產品等 |

---

## 技術規格

| 項目 | 規格 |
|------|------|
| 框架 | PyTorch + Ultralytics YOLOv8 |
| 模型 | YOLOv8-Medium (yolov8m) |
| 輸入尺寸 | 640 × 640 px |
| 預訓練資料 | COCO + TACO |
| 本土微調 | 台灣山區/河岸街景 |
| 推論速度 | ~30ms (T4 GPU) / ~200ms (CPU) |
| 目標 mAP@0.5 | ≥ 0.65 |

---

## 常見問題

**Q: 訓練時 GPU VRAM 不足**  
A: 降低 batch size：`python train.py --mode baseline`，然後在 `train.py` 中修改 `"batch": 8`

**Q: Street View API 每日限額**  
A: 免費方案每月 $200 美元額度，約 25,000 次/日。建議只爬取熱點座標 × 2 個方向（而非4個）

**Q: 沒有 GPU 怎麼辦**  
A: 使用 Google Colab：https://colab.research.google.com  
選擇執行階段 → 變更執行階段類型 → GPU

**Q: 標注太耗時**  
A: 使用 Roboflow 的 AI 自動標注功能（Autodistill），或從 TACO 直接使用現有標注

---

## 聯絡

報告學生：劉政廷 B11323222  
指導教授：黃登揚教授  
課程：類神經網路與深度學習
