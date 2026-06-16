"""
train.py — 完整訓練流程
執行方式：python train.py [--mode baseline|finetune|full]
"""

import argparse
import os
import sys
import yaml
import shutil
from pathlib import Path
from datetime import datetime

from ultralytics import YOLO


# ══════════════════════════════════════════════════════════════════════════════
# 設定
# ══════════════════════════════════════════════════════════════════════════════
CONFIGS = {
    "baseline": {
        "description": "TACO 資料集 Baseline 訓練",
        "data":    "data/taco.yaml",
        "model":   "yolov8m.pt",
        "epochs":  60,
        "batch":   16,
        "imgsz":   640,
        "lr0":     0.01,
        "freeze":  0,       # 不凍結
        "name":    "taco_baseline",
    },
    "finetune": {
        "description": "台灣場景 Fine-tuning（接續 baseline）",
        "data":    "data/taiwan.yaml",
        "model":   "models/taco_baseline.pt",   # 使用 baseline 權重
        "epochs":  40,
        "batch":   8,
        "imgsz":   640,
        "lr0":     0.001,   # 較小 learning rate
        "freeze":  10,      # 凍結前 10 層（Backbone 低層）
        "name":    "taiwan_finetune",
    },
    "full": {
        "description": "完整聯合訓練（TACO + 台灣資料集）",
        "data":    "data/combined.yaml",
        "model":   "yolov8m.pt",
        "epochs":  80,
        "batch":   16,
        "imgsz":   640,
        "lr0":     0.01,
        "freeze":  0,
        "name":    "full_combined",
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# 資料集 YAML 產生
# ══════════════════════════════════════════════════════════════════════════════
WASTE_CLASSES = [
    # 民生垃圾
    "Aluminium foil", "Battery", "Bottle", "Bottle cap",
    "Can", "Carton", "Cup", "Lid", "Other plastic",
    "Plastic bag & wrapper", "Plastic container", "Pop tab",
    "Straw", "Styrofoam piece", "Unlabeled litter", "Cigarette",
    # 大型廢棄物
    "Shoe", "Rope & strings", "Broken glass",
    # 有害廢棄物
    "Chemical bottle", "Oil drum",
    # 營建廢料
    "Brick", "Concrete debris", "Asbestos sheet",
    # 廢輪胎 / 廢家電
    "Tire", "Electronic waste",
]

def create_dataset_yamls():
    """自動產生訓練用的 dataset YAML 檔"""
    os.makedirs("data", exist_ok=True)

    # ── TACO dataset yaml ───────────────────────────────────────────────────
    taco_yaml = {
        "path": str(Path("data/taco").absolute()),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    len(WASTE_CLASSES),
        "names": WASTE_CLASSES,
    }
    with open("data/taco.yaml", "w", encoding="utf-8") as f:
        yaml.dump(taco_yaml, f, allow_unicode=True, default_flow_style=False)
    print("✅ 建立 data/taco.yaml")

    # ── Taiwan dataset yaml ─────────────────────────────────────────────────
    taiwan_yaml = {
        "path": str(Path("data/taiwan").absolute()),
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(WASTE_CLASSES),
        "names": WASTE_CLASSES,
    }
    with open("data/taiwan.yaml", "w", encoding="utf-8") as f:
        yaml.dump(taiwan_yaml, f, allow_unicode=True, default_flow_style=False)
    print("✅ 建立 data/taiwan.yaml")

    # ── Combined yaml ───────────────────────────────────────────────────────
    combined_yaml = {
        "path": str(Path("data/combined").absolute()),
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(WASTE_CLASSES),
        "names": WASTE_CLASSES,
    }
    with open("data/combined.yaml", "w", encoding="utf-8") as f:
        yaml.dump(combined_yaml, f, allow_unicode=True, default_flow_style=False)
    print("✅ 建立 data/combined.yaml")


# ══════════════════════════════════════════════════════════════════════════════
# 訓練主流程
# ══════════════════════════════════════════════════════════════════════════════
def train(mode: str, resume: bool = False, device: str = "auto"):
    cfg = CONFIGS[mode]
    print(f"\n{'='*60}")
    print(f"🚀 開始訓練：{cfg['description']}")
    print(f"   模型：{cfg['model']}")
    print(f"   Epochs：{cfg['epochs']}  Batch：{cfg['batch']}  ImgSz：{cfg['imgsz']}")
    print(f"{'='*60}\n")

    # 確認資料集 YAML 存在
    if not os.path.exists(cfg["data"]):
        print(f"⚠️  找不到 {cfg['data']}，正在自動建立...")
        create_dataset_yamls()

    # 確認模型權重存在（finetune 模式）
    if mode == "finetune" and not os.path.exists(cfg["model"]):
        print("⚠️  找不到 baseline 權重，請先執行 python train.py --mode baseline")
        sys.exit(1)

    # 載入模型
    model = YOLO(cfg["model"])

    # 訓練參數
    train_args = dict(
        data      = cfg["data"],
        epochs    = cfg["epochs"],
        batch     = cfg["batch"],
        imgsz     = cfg["imgsz"],
        lr0       = cfg["lr0"],
        lrf       = 0.01,           # 最終 LR = lr0 × lrf
        momentum  = 0.937,
        weight_decay = 0.0005,
        warmup_epochs = 3,
        warmup_momentum = 0.8,
        # Augmentation
        augment   = True,
        degrees   = 15.0,
        translate = 0.1,
        scale     = 0.5,
        shear     = 2.0,
        perspective = 0.0,
        flipud    = 0.3,
        fliplr    = 0.5,
        mosaic    = 1.0,
        mixup     = 0.1,
        copy_paste = 0.1,
        # 訓練控制
        patience  = 15,             # Early stopping
        save      = True,
        save_period = 5,            # 每 5 epoch 存一次 checkpoint
        resume    = resume,
        name      = cfg["name"],
        project   = "runs/detect",
        device    = device,
        workers   = 4,
        verbose   = True,
        plots     = True,
    )

    # Freeze（Fine-tuning 凍結層）
    if cfg["freeze"] > 0:
        train_args["freeze"] = cfg["freeze"]
        print(f"🔒 凍結前 {cfg['freeze']} 層（Transfer Learning）")

    # 開始訓練
    results = model.train(**train_args)

    # 儲存最佳模型至 models/ 目錄
    os.makedirs("models", exist_ok=True)
    best_weight = Path(f"runs/detect/{cfg['name']}/weights/best.pt")
    if best_weight.exists():
        dest = Path(f"models/{cfg['name']}.pt")
        shutil.copy(best_weight, dest)
        print(f"\n✅ 最佳模型已儲存至：{dest}")

        # 最終模型：統一命名為 waste_detector.pt
        if mode in ("finetune", "full"):
            shutil.copy(best_weight, "models/waste_detector.pt")
            print("✅ 正式模型儲存：models/waste_detector.pt")

    # 複製訓練結果 CSV
    results_csv = Path(f"runs/detect/{cfg['name']}/results.csv")
    if results_csv.exists():
        os.makedirs("results", exist_ok=True)
        shutil.copy(results_csv, "results/training_results.csv")
        print("✅ 訓練 Log 儲存：results/training_results.csv")

    print(f"\n🎉 訓練完成！")
    print(f"   最終 mAP@0.5     : {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}" if hasattr(results, 'results_dict') else "")
    print(f"   最終 mAP@0.5:0.95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}" if hasattr(results, 'results_dict') else "")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="廢棄物偵測模型訓練")
    parser.add_argument("--mode",   default="baseline",
                        choices=["baseline", "finetune", "full"],
                        help="訓練模式")
    parser.add_argument("--resume", action="store_true",
                        help="從上次中斷的 checkpoint 繼續訓練")
    parser.add_argument("--device", default="auto",
                        help="訓練裝置：auto / cpu / 0 / 0,1")
    parser.add_argument("--create-yamls", action="store_true",
                        help="只產生 dataset YAML，不訓練")
    args = parser.parse_args()

    if args.create_yamls:
        create_dataset_yamls()
    else:
        train(mode=args.mode, resume=args.resume, device=args.device)
