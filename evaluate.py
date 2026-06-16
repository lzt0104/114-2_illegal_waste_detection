"""
evaluate.py — 模型評估與視覺化報告
執行方式：python evaluate.py --model models/waste_detector.pt --data data/taiwan.yaml
"""

import argparse
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from pathlib import Path
from datetime import datetime

import cv2
from PIL import Image
from ultralytics import YOLO

from utils import get_category


# ══════════════════════════════════════════════════════════════════════════════
# 基礎評估
# ══════════════════════════════════════════════════════════════════════════════
def run_validation(model_path: str, data_yaml: str, split: str = "val"):
    """執行驗證集評估，回傳 metrics dict"""
    print(f"\n{'='*60}")
    print(f"📊 模型評估：{model_path}")
    print(f"   資料集：{data_yaml}  分割：{split}")
    print(f"{'='*60}\n")

    model = YOLO(model_path)
    metrics = model.val(
        data=data_yaml,
        split=split,
        conf=0.35,
        iou=0.5,
        verbose=True,
        plots=True,
        save_json=True,
    )

    results = {
        "model": model_path,
        "data": data_yaml,
        "timestamp": datetime.now().isoformat(),
        "mAP50":    float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.p.mean()),
        "recall":    float(metrics.box.r.mean()),
        "f1":        float(metrics.box.f1.mean()) if hasattr(metrics.box, "f1") else None,
        "per_class": {},
        "pr_curve":  None,  # 由下方填入
    }

    # 從 YOLO metrics 嘗試擷取整體 PR 曲線（recall_curve / precision_curve）
    try:
        # Ultralytics ≥8.1 在 metrics.box 中提供 curves 資料
        r_curve = np.array(metrics.box.curves[0])  # recall axis
        p_curve = np.array(metrics.box.curves[1])  # precision axis
        if r_curve.ndim > 1:
            r_curve = r_curve.mean(axis=0)
            p_curve = p_curve.mean(axis=0)
        results["pr_curve"] = [r_curve.tolist(), p_curve.tolist()]
    except Exception:
        # fallback：不存真實曲線，plot_metrics_dashboard 會使用估計線
        results["pr_curve"] = None

    # 各類別效能
    names = model.names
    for i, name in names.items():
        if i < len(metrics.box.ap):
            results["per_class"][name] = {
                "ap50": float(metrics.box.ap50[i]),
                "precision": float(metrics.box.p[i]) if i < len(metrics.box.p) else None,
                "recall": float(metrics.box.r[i]) if i < len(metrics.box.r) else None,
            }

    # 儲存 JSON
    os.makedirs("results", exist_ok=True)
    out_path = f"results/eval_{Path(model_path).stem}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 評估結果儲存：{out_path}")

    return results, model


# ══════════════════════════════════════════════════════════════════════════════
# 視覺化：效能圖表
# ══════════════════════════════════════════════════════════════════════════════
def plot_metrics_dashboard(results: dict, output_dir: str = "results"):
    """繪製 4 格評估儀表板"""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("廢棄物辨識系統 — 模型效能評估報告", fontsize=16, fontweight="bold", y=0.98)

    # 1. 整體指標 Bar Chart
    ax1 = axes[0, 0]
    metrics_names = ["mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall"]
    metrics_vals  = [
        results["mAP50"],
        results["mAP50_95"],
        results["precision"],
        results["recall"]
    ]
    colors = ["#2ecc71", "#27ae60", "#3498db", "#2980b9"]
    bars = ax1.bar(metrics_names, metrics_vals, color=colors, width=0.5, edgecolor="white")
    ax1.set_ylim(0, 1.1)
    ax1.set_ylabel("Score")
    ax1.set_title("Overall Performance Metrics")
    ax1.axhline(0.6, color="red", linestyle="--", alpha=0.5, label="Target: 0.6")
    ax1.legend()
    for bar, val in zip(bars, metrics_vals):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    # 2. 各類別 mAP@0.5 (水平 bar)
    ax2 = axes[0, 1]
    per_class = results.get("per_class", {})
    if per_class:
        class_names = list(per_class.keys())[:15]  # 最多顯示 15 類
        class_ap50  = [per_class[c]["ap50"] for c in class_names]
        # 按 AP 排序
        sorted_pairs = sorted(zip(class_names, class_ap50), key=lambda x: x[1])
        class_names, class_ap50 = zip(*sorted_pairs) if sorted_pairs else ([], [])

        colors_cls = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(class_names)))
        ax2.barh(class_names, class_ap50, color=colors_cls, edgecolor="white")
        ax2.set_xlim(0, 1.0)
        ax2.set_xlabel("AP@0.5")
        ax2.set_title("Per-Class AP@0.5")
        ax2.axvline(0.5, color="red", linestyle="--", alpha=0.5)
        ax2.grid(axis="x", alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "No per-class data", ha="center", va="center",
                 transform=ax2.transAxes, fontsize=12)
        ax2.set_title("Per-Class AP@0.5")

    # 3. Precision-Recall 曲線（優先讀取 YOLO 實際輸出，fallback 為估計曲線）
    ax3 = axes[1, 0]
    pr_data = results.get("pr_curve")   # shape: (2, N) — [recall_arr, precision_arr]
    if pr_data is not None:
        r_arr = np.asarray(pr_data[0])
        p_arr = np.asarray(pr_data[1])
        label = f"實際 PR 曲線（mAP@0.5={results['mAP50']:.3f}）"
        note  = ""
    else:
        # 用 precision/recall 工作點畫估計曲線（線性近似）
        p0, r0 = results["precision"], results["recall"]
        r_arr = np.array([0.0, r0, 1.0])
        p_arr = np.array([1.0, p0, 0.0])
        label = f"估計 PR（mAP@0.5={results['mAP50']:.3f}）"
        note  = "（訓練後執行 evaluate.py 可取得精確曲線）"
    ax3.plot(r_arr, p_arr, "b-", linewidth=2, label=label)
    ax3.fill_between(r_arr, p_arr, alpha=0.15, color="blue")
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1.05)
    ax3.set_xlabel("Recall")
    ax3.set_ylabel("Precision")
    ax3.set_title("Precision-Recall Curve")
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3)
    if note:
        ax3.text(0.03, 0.05, note, fontsize=8, color="gray", transform=ax3.transAxes)

    # 4. 模型資訊摘要
    ax4 = axes[1, 1]
    ax4.axis("off")
    summary_text = [
        ("模型", Path(results["model"]).name),
        ("評估時間", results["timestamp"][:19]),
        ("mAP@0.5", f"{results['mAP50']:.4f}"),
        ("mAP@0.5:0.95", f"{results['mAP50_95']:.4f}"),
        ("Precision", f"{results['precision']:.4f}"),
        ("Recall", f"{results['recall']:.4f}"),
        ("辨識類別數", str(len(results.get("per_class", {})))),
    ]
    y_pos = 0.9
    ax4.text(0.05, y_pos, "評估摘要", fontsize=13, fontweight="bold",
             transform=ax4.transAxes)
    y_pos -= 0.08
    for key, val in summary_text:
        ax4.text(0.05, y_pos, f"{key}：", fontsize=10, color="#555",
                 transform=ax4.transAxes)
        ax4.text(0.45, y_pos, val, fontsize=10, fontweight="bold",
                 transform=ax4.transAxes)
        y_pos -= 0.08

    # 達標判斷
    is_pass = results["mAP50"] >= 0.6
    status_text = "✅ 達到目標 mAP≥0.6" if is_pass else "⚠️  未達目標 mAP≥0.6"
    status_color = "green" if is_pass else "red"
    ax4.text(0.05, 0.05, status_text, fontsize=12, fontweight="bold",
             color=status_color, transform=ax4.transAxes,
             bbox=dict(boxstyle="round,pad=0.3", facecolor=("lightgreen" if is_pass else "lightyellow")))

    plt.tight_layout()
    out_path = f"{output_dir}/metrics_dashboard.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ 效能儀表板儲存：{out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 視覺化：Grad-CAM 熱力圖
# ══════════════════════════════════════════════════════════════════════════════
def generate_gradcam(model_path: str, image_paths: list, output_dir: str = "results/gradcam"):
    """
    為指定影像產生 Grad-CAM 解釋熱力圖。
    需要安裝：pip install grad-cam
    """
    try:
        import torch
        from pytorch_grad_cam import GradCAM, EigenCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
    except ImportError:
        print("⚠️  請安裝：pip install grad-cam")
        return

    os.makedirs(output_dir, exist_ok=True)
    model_yolo = YOLO(model_path)
    model_pt = model_yolo.model.model  # 取出 PyTorch nn.Module

    # 選擇目標層（YOLOv8 最後卷積層）
    target_layer = model_pt[-2]

    cam = EigenCAM(model_pt, [target_layer])

    for img_path in image_paths:
        img = cv2.imread(img_path)
        img = cv2.resize(img, (640, 640))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb_float = np.float32(rgb) / 255.0

        input_tensor = preprocess_image(rgb_float,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225])

        grayscale_cam = cam(input_tensor=input_tensor)[0]
        visualization = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)

        # 拼接原圖 + 熱力圖
        combined = np.hstack([rgb, visualization])
        out_path = os.path.join(output_dir, f"gradcam_{Path(img_path).name}")
        cv2.imwrite(out_path, cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
        print(f"✅ Grad-CAM 儲存：{out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 視覺化：推論範例
# ══════════════════════════════════════════════════════════════════════════════
def visualize_predictions(model_path: str, image_dir: str,
                           num_samples: int = 8, output_dir: str = "results"):
    """從測試資料夾隨機抽樣，產生預測結果拼圖"""
    import random
    model = YOLO(model_path)
    os.makedirs(output_dir, exist_ok=True)

    img_paths = list(Path(image_dir).glob("*.jpg")) + list(Path(image_dir).glob("*.png"))
    if not img_paths:
        print(f"⚠️  {image_dir} 中沒有影像")
        return

    samples = random.sample(img_paths, min(num_samples, len(img_paths)))
    n_cols = 4
    n_rows = (len(samples) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 4))
    axes = np.array(axes).flatten()

    for ax, img_path in zip(axes, samples):
        results = model(str(img_path), conf=0.35, verbose=False)[0]
        annotated = results.plot()  # BGR
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        ax.imshow(annotated_rgb)
        ax.axis("off")
        n_det = len(results.boxes)
        ax.set_title(f"{img_path.name[:20]}\n{n_det} detection(s)",
                     fontsize=8)

    for ax in axes[len(samples):]:
        ax.axis("off")

    plt.suptitle("Sample Predictions", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = f"{output_dir}/sample_predictions.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"✅ 預測樣本圖儲存：{out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 主程式
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="模型評估工具")
    parser.add_argument("--model", default="models/waste_detector.pt", help="模型路徑")
    parser.add_argument("--data",  default="data/taiwan.yaml", help="Dataset YAML")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="評估分割")
    parser.add_argument("--images", default="data/taiwan/images/test", help="推論展示影像目錄")