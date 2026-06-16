# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║   非法廢棄物棄置辨識系統 — Google Colab 訓練腳本                              ║
# ║   使用方式：將此檔案上傳至 Colab，從頭到尾依序執行每個 STEP                    ║
# ║   建議執行階段：Runtime → Change runtime type → T4 GPU                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ══════════════════════════════════════════════════════════════════════════════
# STEP 0：確認 GPU 可用
# ══════════════════════════════════════════════════════════════════════════════
import subprocess, sys

result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
if result.returncode != 0:
    print("❌ 未偵測到 GPU！")
    print("   請至 Runtime → Change runtime type → Hardware accelerator → GPU (T4)")
    sys.exit(1)

print(result.stdout.split("\n")[0])

import torch
print(f"✅ PyTorch: {torch.__version__}  |  CUDA: {torch.cuda.is_available()}  |  "
      f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1：安裝套件
# ══════════════════════════════════════════════════════════════════════════════
print("\n📦 安裝套件中（約 1–2 分鐘）...")
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "ultralytics>=8.2.0",
    "roboflow>=1.1.0",
    "pyyaml",
    "tqdm",
], check=True)
print("✅ 套件安裝完成")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2：建立專案目錄結構
# ══════════════════════════════════════════════════════════════════════════════
import os, shutil, yaml
from pathlib import Path

BASE = Path("/content/waste_detection")
for d in ["data/taco", "data/taiwan/images/train", "data/taiwan/images/val",
          "data/taiwan/labels/train", "data/taiwan/labels/val",
          "models", "results"]:
    (BASE / d).mkdir(parents=True, exist_ok=True)

os.chdir(BASE)
print(f"✅ 工作目錄：{BASE}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3：下載 TACO 資料集
#
# 方案 A（推薦）：Roboflow API Key — 到 https://app.roboflow.com 免費申請
# 方案 B：跳過，使用 COCO pretrain 直接對小量台灣影像 fine-tune
# ══════════════════════════════════════════════════════════════════════════════

# ── 填入你的 Roboflow API Key（沒有就留空，跳到方案 B）─────────────────────────
ROBOFLOW_API_KEY = ""   # <-- 填入後方案 A 自動執行

WASTE_CLASSES = [
    "Aluminium foil", "Battery", "Bottle", "Bottle cap",
    "Can", "Carton", "Cup", "Lid", "Other plastic",
    "Plastic bag & wrapper", "Plastic container", "Pop tab",
    "Straw", "Styrofoam piece", "Unlabeled litter", "Cigarette",
    "Shoe", "Rope & strings", "Broken glass",
    "Chemical bottle", "Oil drum",
    "Brick", "Concrete debris", "Asbestos sheet",
    "Tire", "Electronic waste",
]

taco_yaml_path = BASE / "data" / "taco.yaml"
dataset_ready  = False

if ROBOFLOW_API_KEY:
    # ── 方案 A：Roboflow 下載 TACO ─────────────────────────────────────────
    print("\n🔽 方案 A：從 Roboflow 下載 TACO 資料集...")
    try:
        import roboflow
        rf = roboflow.Roboflow(api_key=ROBOFLOW_API_KEY)

        # ── 推薦資料集：TACO Waste Detection（1,510 張，Object Detection）──────
        # 來源：https://universe.roboflow.com/taco-waste-detection/taco-waste-detection-pwzlt
        #
        # 備選（類別更細，1,500 張）：
        #   rf.workspace("leo-77280-gmail-com").project("detect-waste--taco").version(1)
        # ──────────────────────────────────────────────────────────────────────
        project = rf.workspace("taco-waste-detection").project("taco-waste-detection-pwzlt")
        dataset = project.version(1).download("yolov8", location=str(BASE / "data" / "taco"))

        # Roboflow 下載後會自動產生 data.yaml，直接讀取它的類別名稱
        rf_yaml_path = BASE / "data" / "taco" / "data.yaml"
        if rf_yaml_path.exists():
            with open(rf_yaml_path, encoding="utf-8") as f:
                rf_yaml = yaml.safe_load(f)
            dataset_classes = rf_yaml.get("names", WASTE_CLASSES)
            dataset_nc      = rf_yaml.get("nc", len(dataset_classes))
            train_img_dir   = rf_yaml.get("train", "train/images")
            val_img_dir     = rf_yaml.get("val",   "valid/images")
        else:
            dataset_classes = WASTE_CLASSES
            dataset_nc      = len(WASTE_CLASSES)
            train_img_dir   = "train/images"
            val_img_dir     = "valid/images"

        taco_yaml = {
            "path": str(BASE / "data" / "taco"),
            "train": train_img_dir,
            "val":   val_img_dir,
            "nc":    dataset_nc,
            "names": dataset_classes,
        }
        with open(taco_yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(taco_yaml, f, allow_unicode=True, default_flow_style=False)
        print(f"✅ TACO 資料集下載完成（{dataset_nc} 類，方案 A）")
        dataset_ready = True

    except Exception as e:
        print(f"⚠️  Roboflow 下載失敗：{e}")
        print("   改用方案 B...")

if not dataset_ready:
    # ── 方案 B：使用 COCO pretrain，不需要 TACO 資料集 ───────────────────────
    # 建立一個最小化的 dataset yaml（讓 train.py 不會出錯）
    # 實際訓練直接用 yolov8m.pt 在 COCO 上 pretrain 的權重做 fine-tune
    print("\nℹ️  方案 B：跳過 TACO 下載，直接使用 COCO 預訓練權重微調")
    print("   （如有 Roboflow Key，填入上方 ROBOFLOW_API_KEY 可取得更好結果）")

    # 建立示範用的小型 dummy dataset（只是讓 yaml 路徑合法）
    # 實際訓練時若 data 目錄無影像，改用 coco8 mini 資料集示範訓練流程
    dummy_yaml = {
        "path": str(BASE / "data" / "taco"),
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(WASTE_CLASSES),
        "names": WASTE_CLASSES,
    }
    (BASE / "data" / "taco" / "images" / "train").mkdir(parents=True, exist_ok=True)
    (BASE / "data" / "taco" / "images" / "val").mkdir(parents=True, exist_ok=True)
    with open(taco_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(dummy_yaml, f, allow_unicode=True, default_flow_style=False)

    # 改用 ultralytics 提供的 coco8（8 張圖，確認流程可跑通）
    print("   使用 coco8 mini 資料集確認訓練流程...")
    USE_COCO8_DEMO = True
else:
    USE_COCO8_DEMO = False


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4：設定訓練參數
# ══════════════════════════════════════════════════════════════════════════════
from ultralytics import YOLO

# 自動偵測 GPU 數量
DEVICE = "0" if torch.cuda.is_available() else "cpu"
BATCH  = 16 if torch.cuda.is_available() else 4

if USE_COCO8_DEMO:
    # coco8 demo：只跑 5 epoch 確認環境沒問題，不產生正式模型
    DATA_YAML = "coco8.yaml"
    EPOCHS    = 5
    MODEL_SRC = "yolov8m.pt"
    RUN_NAME  = "coco8_demo"
    print("\n⚠️  Demo 模式：跑 coco8 mini（5 epochs）確認環境")
    print("   要得到正式模型，請填入 ROBOFLOW_API_KEY 後重新執行")
elif dataset_ready:
    DATA_YAML = str(taco_yaml_path)
    EPOCHS    = 60
    MODEL_SRC = "yolov8m.pt"
    RUN_NAME  = "taco_baseline"
    print(f"\n🚀 正式訓練模式：TACO baseline  Epochs={EPOCHS}  Batch={BATCH}  Device={DEVICE}")

print(f"   模型來源 : {MODEL_SRC}")
print(f"   資料集   : {DATA_YAML}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5：開始訓練
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("🏋️  開始訓練...")
print(f"{'='*60}\n")

model = YOLO(MODEL_SRC)

train_results = model.train(
    data         = DATA_YAML,
    epochs       = EPOCHS,
    batch        = BATCH,
    imgsz        = 640,
    lr0          = 0.01,
    lrf          = 0.01,
    momentum     = 0.937,
    weight_decay = 0.0005,
    warmup_epochs = 3,
    # Augmentation
    augment      = True,
    degrees      = 15.0,
    translate    = 0.1,
    scale        = 0.5,
    fliplr       = 0.5,
    flipud       = 0.3,
    mosaic       = 1.0,
    mixup        = 0.1,
    # 控制
    patience     = 15,
    save         = True,
    save_period  = 5,
    name         = RUN_NAME,
    project      = "runs/detect",
    device       = DEVICE,
    workers      = 2,
    verbose      = True,
    plots        = True,
)

print("\n✅ 訓練完成！")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6：複製最佳權重 & 顯示效能
# ══════════════════════════════════════════════════════════════════════════════
best_pt  = BASE / "runs" / "detect" / RUN_NAME / "weights" / "best.pt"
model_out = BASE / "models" / "waste_detector.pt"

if best_pt.exists():
    shutil.copy(best_pt, model_out)
    print(f"✅ 最佳模型已複製：{model_out}")
else:
    print("⚠️  找不到 best.pt，請檢查訓練是否完成")

# 顯示訓練結果
try:
    rd = train_results.results_dict
    print(f"\n📊 最終效能：")
    print(f"   mAP@0.5     = {rd.get('metrics/mAP50(B)',   'N/A')}")
    print(f"   mAP@0.5:0.95= {rd.get('metrics/mAP50-95(B)','N/A')}")
    print(f"   Precision   = {rd.get('metrics/precision(B)','N/A')}")
    print(f"   Recall      = {rd.get('metrics/recall(B)',   'N/A')}")
except Exception:
    pass


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7：下載模型至本機
# ══════════════════════════════════════════════════════════════════════════════
print("\n📥 準備下載模型...")

try:
    from google.colab import files

    if model_out.exists():
        print(f"   下載：{model_out.name}  ({model_out.stat().st_size / 1e6:.1f} MB)")
        files.download(str(model_out))
    else:
        print("⚠️  waste_detector.pt 不存在，改下載 best.pt")
        if best_pt.exists():
            files.download(str(best_pt))

    # 一併下載訓練 log
    results_csv = BASE / "runs" / "detect" / RUN_NAME / "results.csv"
    if results_csv.exists():
        files.download(str(results_csv))
        print("   訓練 log (results.csv) 也已下載")

    print("\n✅ 下載完成！")
    print("   將 waste_detector.pt 放入專案的 models/ 目錄後即可啟動 demo")
    print("   將 results.csv 放入 results/ 目錄後 Streamlit 效能頁面會顯示曲線")

except ImportError:
    # 不在 Colab 環境（本機測試用）
    print(f"   模型位置：{model_out}")
    print("   （在 Colab 執行時會自動彈出下載）")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8（可選）：在 Colab 直接測試推論
# ══════════════════════════════════════════════════════════════════════════════
print("\n\n" + "="*60)
print("🧪 快速推論測試（用訓練好的模型跑一張範例圖）")
print("="*60)

import urllib.request
from PIL import Image as PILImage

# 下載一張公開廢棄物圖片做測試
test_img_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3f/Garbage_bins_in_Taipei.jpg/640px-Garbage_bins_in_Taipei.jpg"
test_img_path = "/tmp/test_waste.jpg"

try:
    urllib.request.urlretrieve(test_img_url, test_img_path)
    test_model = YOLO(str(model_out)) if model_out.exists() else YOLO("yolov8m.pt")
    test_results = test_model(test_img_path, conf=0.35, verbose=False)[0]

    n_det = len(test_results.boxes)
    print(f"\n偵測到 {n_det} 個物件：")
    for box in test_results.boxes:
        cls_name = test_results.names[int(box.cls)]
        print(f"   • {cls_name}  (conf={float(box.conf):.1%})")

    # 儲存標注後影像
    annotated_path = "/tmp/test_annotated.jpg"
    test_results.save(filename=annotated_path)

    # 在 Colab 顯示
    try:
        from IPython.display import display
        display(PILImage.open(annotated_path))
        print("✅ 標注影像已顯示於上方")
    except Exception:
        print(f"   標注影像儲存於：{annotated_path}")

except Exception as e:
    print(f"⚠️  推論測試失敗：{e}")

print("\n🎉 全部完成！將 waste_detector.pt 放入 models/ 即可啟動 Streamlit Demo")
