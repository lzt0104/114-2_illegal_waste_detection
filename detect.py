"""
detect.py — 單張/批次影像推論 CLI
執行方式：
  python detect.py --source data/taiwan/images/test/
  python detect.py --source image.jpg --save-txt --gradcam
  python detect.py --source "https://example.com/image.jpg"
"""

import argparse
import os
import sys
import tempfile
import cv2
import numpy as np
import requests
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False

from utils import WASTE_CATEGORY_MAP, get_category


def load_image(source: str) -> np.ndarray:
    """從本地路徑或 URL 載入影像"""
    if source.startswith("http://") or source.startswith("https://"):
        resp = requests.get(source, timeout=10)
        resp.raise_for_status()
        nparr = np.frombuffer(resp.content, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    else:
        return cv2.imread(source)


def detect_single(model: YOLO, img_bgr: np.ndarray, conf: float,
                  source_name: str = "", save_dir: str = "results/detections",
                  save_txt: bool = False, show: bool = False):
    """對單張影像執行偵測並儲存結果"""
    results = model(img_bgr, conf=conf, verbose=False)[0]
    annotated = results.plot()

    # 統計資訊（過濾非廢棄物 COCO 類別）
    detections = []
    for box in results.boxes:
        cls_name = results.names[int(box.cls)]
        cat = get_category(cls_name)
        if cat == "未分類":
            continue
        conf_val = float(box.conf)
        bbox = box.xyxy[0].tolist()
        detections.append((cls_name, cat, conf_val, bbox))

    # 輸出摘要
    print(f"\n📷 {source_name or 'Image'}")
    if detections:
        print(f"   ⚠️  偵測到 {len(detections)} 個廢棄物：")
        for cls, cat, c, _ in detections:
            print(f"      [{cat}] {cls} ({c:.1%})")
    else:
        print("   ✅ 未偵測到廢棄物")

    # 儲存結果
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        stem = Path(source_name).stem if source_name else "result"
        cv2.imwrite(f"{save_dir}/{stem}_annotated.jpg", annotated)

        if save_txt and detections:
            h, w = img_bgr.shape[:2]
            with open(f"{save_dir}/{stem}.txt", "w") as f:
                for i, (_, _, conf_val, bbox) in enumerate(detections):
                    x1, y1, x2, y2 = bbox
                    cx = ((x1 + x2) / 2) / w
                    cy = ((y1 + y2) / 2) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

    if show:
        cv2.imshow("Detection Result", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return detections, annotated


def main():
    parser = argparse.ArgumentParser(description="廢棄物偵測推論工具")
    parser.add_argument("--model",  default="models/best2.pt", help="模型路徑")
    parser.add_argument("--source", required=True,
                        help="影像來源（路徑/目錄/URL）")
    parser.add_argument("--conf",   type=float, default=0.35, help="信心度門檻")
    parser.add_argument("--save-dir", default="results/detections", help="結果儲存目錄")
    parser.add_argument("--save-txt", action="store_true", help="同時儲存 YOLO 格式 label")
    parser.add_argument("--show",   action="store_true", help="即時顯示結果（需 GUI）")
    parser.add_argument("--gradcam", action="store_true", help="產生 Grad-CAM 熱力圖")
    args = parser.parse_args()

    # 載入模型
    if os.path.exists(args.model):
        model = YOLO(args.model)
        print(f"✅ 載入模型：{args.model}")
    else:
        print(f"⚠️  找不到 {args.model}，使用預訓練 COCO 模型")
        model = YOLO("yolov8m.pt")

    source = args.source
    total_detections = 0
    total_images = 0

    # 目錄模式
    if os.path.isdir(source):
        img_paths = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            img_paths += list(Path(source).glob(ext))

        print(f"📂 批次處理 {len(img_paths)} 張影像...")
        iterator = (tqdm(img_paths, unit="張", ncols=70) if _HAS_TQDM
                    else img_paths)
        for img_path in iterator:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"   ⚠️  無法開啟 {img_path.name}，跳過")
                continue
            dets, _ = detect_single(
                model, img, args.conf,
                source_name=str(img_path),
                save_dir=args.save_dir,
                save_txt=args.save_txt,
                show=False
            )
            total_detections += len(dets)
            total_images += 1

        print(f"\n{'='*50}")
        print(f"📊 批次推論完成")
        print(f"   總影像數：{total_images}")
        print(f"   偵測到廢棄物：{total_detections} 個")
        print(f"   結果儲存於：{args.save_dir}")

    # 單張影像（路徑或 URL）
    else:
        try:
            img = load_image(source)
        except Exception as e:
            print(f"❌ 無法載入影像：{e}")
            sys.exit(1)

        dets, annotated = detect_single(
            model, img, args.conf,
            source_name=source,
            save_dir=args.save_dir,
            save_txt=args.save_txt,
            show=args.show
        )

        if args.gradcam and dets:
            print("\n🔥 產生 Grad-CAM 熱力圖...")
            try:
                from evaluate import generate_gradcam
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                    tmp_path = tf.name
                cv2.imwrite(tmp_path, img)
                generate_gradcam(args.model, [tmp_path],
                                 output_dir=f"{args.save_dir}/gradcam")
            except Exception as e:
                print(f"⚠️  Grad-CAM 失敗：{e}")
            finally:
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass


if __name__ == "__main__":
    main()
