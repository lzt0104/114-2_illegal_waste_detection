"""
scripts/prepare_combined.py — 合併 TACO + 台灣本土資料集
產生 data/combined/ 目錄供 train.py --mode full 使用。

執行方式：
  python scripts/prepare_combined.py
  python scripts/prepare_combined.py --taco data/taco --taiwan data/taiwan --out data/combined
"""

import argparse
import os
import shutil
import random
import yaml
from pathlib import Path
from datetime import datetime

# 和 train.py 保持一致的類別清單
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


def collect_images_and_labels(src_dir: Path, split: str) -> list[tuple[Path, Path]]:
    """
    從指定資料集目錄取得 (image_path, label_path) pairs。
    label 不存在時以空標注計（尚未標注的影像）。
    """
    img_dir = src_dir / "images" / split
    lbl_dir = src_dir / "labels" / split

    if not img_dir.exists():
        return []

    pairs = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        for img_path in sorted(img_dir.glob(ext)):
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            pairs.append((img_path, lbl_path))
    return pairs


def copy_pairs(pairs: list[tuple[Path, Path]],
               dst_img_dir: Path, dst_lbl_dir: Path,
               prefix: str = ""):
    """複製影像與 label 至目標目錄，加 prefix 避免檔名衝突"""
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for img_path, lbl_path in pairs:
        new_name = f"{prefix}{img_path.name}"
        shutil.copy(img_path, dst_img_dir / new_name)
        if lbl_path.exists():
            shutil.copy(lbl_path, dst_lbl_dir / (Path(new_name).stem + ".txt"))
        else:
            # 建立空白 label（代表「背景/無廢棄物」影像，對訓練有益）
            (dst_lbl_dir / (Path(new_name).stem + ".txt")).touch()
        copied += 1
    return copied


def write_dataset_yaml(out_dir: Path, nc: int, names: list[str]):
    data = {
        "path": str(out_dir.absolute()),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    nc,
        "names": names,
    }
    yaml_path = out_dir / "combined.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)

    # 同時寫一份至 data/ 根目錄供 train.py 直接存取
    root_yaml = out_dir.parent / "combined.yaml"
    with open(root_yaml, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)

    print(f"✅ Dataset YAML 已寫入：{yaml_path}")
    print(f"✅ Dataset YAML 已同步：{root_yaml}")


def main():
    parser = argparse.ArgumentParser(description="合併 TACO + 台灣本土資料集")
    parser.add_argument("--taco",   default="data/taco",    help="TACO 資料集根目錄")
    parser.add_argument("--taiwan", default="data/taiwan",  help="台灣本土資料集根目錄")
    parser.add_argument("--out",    default="data/combined",help="輸出目錄")
    parser.add_argument("--seed",   type=int, default=42,   help="隨機種子")
    args = parser.parse_args()

    random.seed(args.seed)
    taco_dir   = Path(args.taco)
    taiwan_dir = Path(args.taiwan)
    out_dir    = Path(args.out)

    print("=" * 60)
    print("📦 合併資料集工具")
    print(f"   TACO    : {taco_dir}")
    print(f"   Taiwan  : {taiwan_dir}")
    print(f"   Output  : {out_dir}")
    print(f"   時間    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # ── 驗證來源資料夾 ──────────────────────────────────────────────────────
    sources_ok = True
    for name, d in [("TACO", taco_dir), ("Taiwan", taiwan_dir)]:
        if not d.exists():
            print(f"⚠️  找不到 {name} 資料夾：{d}")
            sources_ok = False
    if not sources_ok:
        print("\n請先執行以下指令準備資料集：")
        print("  python scripts/collect_data.py --taco-only   # 下載 TACO")
        print("  python scripts/collect_data.py --gsv-key KEY  # 爬取台灣街景")
        return

    # ── 逐分割合併 ──────────────────────────────────────────────────────────
    total_stats = {}
    for split in ("train", "val", "test"):
        taco_pairs   = collect_images_and_labels(taco_dir,   split)
        taiwan_pairs = collect_images_and_labels(taiwan_dir, split)

        if not taco_pairs and not taiwan_pairs:
            print(f"ℹ️  {split}: 兩個資料集均無資料，跳過")
            continue

        dst_img = out_dir / "images" / split
        dst_lbl = out_dir / "labels" / split

        n_taco   = copy_pairs(taco_pairs,   dst_img, dst_lbl, prefix="taco_")
        n_taiwan = copy_pairs(taiwan_pairs, dst_img, dst_lbl, prefix="tw_")

        total = n_taco + n_taiwan
        total_stats[split] = {"taco": n_taco, "taiwan": n_taiwan, "total": total}
        print(f"✅ {split:5s}: TACO={n_taco:4d}  Taiwan={n_taiwan:4d}  合計={total:4d}")

    # ── 產生 YAML ────────────────────────────────────────────────────────────
    write_dataset_yaml(out_dir, nc=len(WASTE_CLASSES), names=WASTE_CLASSES)

    # ── 摘要 ─────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("📊 合併完成！")
    for split, s in total_stats.items():
        print(f"   {split:5s}: {s['total']} 張（TACO {s['taco']} + Taiwan {s['taiwan']}）")
    print(f"\n👉 下一步：python train.py --mode full --device auto")
    print("=" * 60)


if __name__ == "__main__":
    main()
