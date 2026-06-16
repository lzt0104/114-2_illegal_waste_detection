"""
scripts/collect_data.py — 資料蒐集腳本
- 從環保署開放資料下載非法棄置熱點
- 從 Google Street View API 爬取對應影像
- 整理成 YOLO 訓練資料結構

執行方式：
  python scripts/collect_data.py --gsv-key YOUR_API_KEY --max-images 500
"""

import os
import sys
import time
import json
import argparse
import random
import shutil
from pathlib import Path
from datetime import datetime

import requests
import pandas as pd
from PIL import Image
import io
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════════════════
# 環保署資料下載
# ══════════════════════════════════════════════════════════════════════════════
EPA_API_URL = "https://data.moenv.gov.tw/api/v2/ee_p_40"  # 非法棄置案地點位資訊
EPA_FIELDS = "COUNTY,TOWNSHIP,ADDRESS,LATITUDE,LONGITUDE,ILLEGAL_TYPE,RECORD_DATE"

def download_epa_hotspots(api_key: str = "", limit: int = 1000) -> pd.DataFrame:
    """
    從環保署 OpenData 下載非法棄置熱點座標。
    若無 API Key，使用內建的測試座標。
    """
    print("📡 下載環保署非法棄置資料...")

    if api_key:
        try:
            params = {
                "api_key": api_key,
                "limit": limit,
                "fields": EPA_FIELDS,
                "format": "json"
            }
            resp = requests.get(EPA_API_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            records = data.get("records", [])
            df = pd.DataFrame(records)
            df = df.rename(columns={
                "LATITUDE": "lat",
                "LONGITUDE": "lng",
                "COUNTY": "county",
                "ADDRESS": "address",
                "ILLEGAL_TYPE": "waste_type"
            })
            df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
            df["lng"] = pd.to_numeric(df["lng"], errors="coerce")
            df = df.dropna(subset=["lat", "lng"])
            # 過濾台灣合理範圍
            df = df[(df["lat"] > 21.5) & (df["lat"] < 25.5) &
                    (df["lng"] > 119.0) & (df["lng"] < 122.5)]
            print(f"✅ 下載完成，共 {len(df)} 筆熱點資料")
            return df
        except Exception as e:
            print(f"⚠️  API 請求失敗：{e}，使用預設測試座標")

    # Fallback：台灣各縣市代表性座標（偏遠山區/河岸）
    fallback_data = [
        {"lat": 24.1477, "lng": 120.6736, "county": "台中市", "address": "大坑山區", "waste_type": "民生垃圾"},
        {"lat": 25.0478, "lng": 121.5319, "county": "台北市", "address": "木柵山區", "waste_type": "民生垃圾"},
        {"lat": 22.9973, "lng": 120.2269, "county": "台南市", "address": "曾文溪河岸", "waste_type": "營建廢料"},
        {"lat": 22.6273, "lng": 120.3014, "county": "高雄市", "address": "旗山溪河岸", "waste_type": "大型廢棄物"},
        {"lat": 23.9602, "lng": 121.6011, "county": "花蓮縣", "address": "木瓜溪旁", "waste_type": "有害廢棄物"},
        {"lat": 23.7004, "lng": 120.5449, "county": "南投縣", "address": "集集山區", "waste_type": "民生垃圾"},
        {"lat": 25.1276, "lng": 121.7392, "county": "基隆市", "address": "山區產業道路", "waste_type": "民生垃圾"},
        {"lat": 24.8039, "lng": 121.0078, "county": "新竹縣", "address": "頭前溪河岸", "waste_type": "營建廢料"},
        {"lat": 23.4800, "lng": 120.4491, "county": "嘉義縣", "address": "朴子溪旁", "waste_type": "大型廢棄物"},
        {"lat": 23.6978, "lng": 120.9605, "county": "雲林縣", "address": "北港溪河岸", "waste_type": "有害廢棄物"},
        # 更多河岸座標（用於擴充）
        {"lat": 24.9921, "lng": 121.3010, "county": "桃園市", "address": "老街溪河岸", "waste_type": "民生垃圾"},
        {"lat": 24.4493, "lng": 120.9418, "county": "苗栗縣", "address": "後龍溪河岸", "waste_type": "民生垃圾"},
        {"lat": 25.0001, "lng": 121.4600, "county": "新北市", "address": "新店溪旁", "waste_type": "民生垃圾"},
        {"lat": 22.3606, "lng": 120.5826, "county": "屏東縣", "address": "潮州山區", "waste_type": "大型廢棄物"},
        {"lat": 22.7583, "lng": 121.1444, "county": "台東縣", "address": "秀姑巒溪旁", "waste_type": "民生垃圾"},
    ]
    df = pd.DataFrame(fallback_data)
    print(f"ℹ️  使用 {len(df)} 個預設測試座標")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Google Street View 爬取
# ══════════════════════════════════════════════════════════════════════════════
def fetch_streetview_image(
    lat: float, lng: float, api_key: str,
    size: str = "640x640",
    headings: list = None,
    fov: int = 90,
    pitch: int = 0
) -> list:
    """
    爬取指定座標的 Street View 影像（多個朝向）。
    回傳：[(PIL.Image, metadata), ...]
    """
    if headings is None:
        headings = [0, 90, 180, 270]  # 東南西北四個方向

    images = []
    base_url = "https://maps.googleapis.com/maps/api/streetview"

    for heading in headings:
        params = {
            "size": size,
            "location": f"{lat},{lng}",
            "heading": heading,
            "fov": fov,
            "pitch": pitch,
            "key": api_key,
            "return_error_code": "true"
        }
        try:
            resp = requests.get(base_url, params=params, timeout=15)
            if resp.status_code == 200 and resp.headers.get("Content-Type", "").startswith("image"):
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                meta = {
                    "lat": lat, "lng": lng,
                    "heading": heading, "fov": fov,
                    "size": size
                }
                images.append((img, meta))
        except Exception as e:
            print(f"  ⚠️  ({lat:.4f},{lng:.4f}) heading={heading} 失敗：{e}")
        time.sleep(0.1)  # 限速

    return images


def demo_download_without_api(output_dir: str, count: int = 20):
    """
    無 API Key 時，從公開圖片來源下載廢棄物示範影像（用於功能驗證）。
    """
    print("ℹ️  無 API Key，下載公開廢棄物示範影像用於測試...")
    os.makedirs(output_dir, exist_ok=True)

    # 使用 TACO 資料集 GitHub 範例圖片（公開）
    demo_urls = [
        "https://source.roboflow.com/uDjT4bmyUNoBHrLeqc4B/01ERKNXOAFE4KFpXHYKi/thumb.jpg",
        "https://source.roboflow.com/uDjT4bmyUNoBHrLeqc4B/01ERKNY3DOJB7E3XAOBV/thumb.jpg",
    ]

    downloaded = 0
    for i, url in enumerate(demo_urls):
        try:
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200:
                img_path = os.path.join(output_dir, f"demo_{i:04d}.jpg")
                with open(img_path, "wb") as f:
                    f.write(resp.content)
                downloaded += 1
        except Exception:
            pass

    print(f"✅ 下載 {downloaded} 張示範影像至 {output_dir}")
    return downloaded


# ══════════════════════════════════════════════════════════════════════════════
# 資料集目錄結構建立
# ══════════════════════════════════════════════════════════════════════════════
def setup_dataset_structure(base_dir: str = "data/taiwan"):
    """建立 YOLO 格式資料集目錄結構"""
    dirs = [
        f"{base_dir}/images/train",
        f"{base_dir}/images/val",
        f"{base_dir}/images/test",
        f"{base_dir}/labels/train",
        f"{base_dir}/labels/val",
        f"{base_dir}/labels/test",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(f"✅ 建立資料集目錄：{base_dir}")


def split_dataset(raw_dir: str, output_dir: str,
                  train_ratio: float = 0.7,
                  val_ratio: float = 0.2):
    """
    將爬取的原始影像分割為 train/val/test 集，
    並產生空白 label 檔（待手動標注或用 Roboflow 自動標注）
    """
    raw_images = list(Path(raw_dir).glob("*.jpg")) + list(Path(raw_dir).glob("*.png"))
    random.shuffle(raw_images)

    n = len(raw_images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": raw_images[:n_train],
        "val":   raw_images[n_train:n_train + n_val],
        "test":  raw_images[n_train + n_val:],
    }

    total_copied = 0
    for split, imgs in splits.items():
        img_dir = Path(output_dir) / "images" / split
        lbl_dir = Path(output_dir) / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in imgs:
            dest = img_dir / img_path.name
            shutil.copy(img_path, dest)
            # 建立空白 label 檔（待標注）
            lbl_path = lbl_dir / (img_path.stem + ".txt")
            lbl_path.touch()
            total_copied += 1

    print(f"✅ 資料分割完成：train={len(splits['train'])} / val={len(splits['val'])} / test={len(splits['test'])}")
    print(f"   ⚠️  label 檔為空白，請使用 LabelImg 或 Roboflow 進行標注！")
    return splits


# ══════════════════════════════════════════════════════════════════════════════
# TACO Dataset 自動下載
# ══════════════════════════════════════════════════════════════════════════════
def download_taco(output_dir: str = "data/taco"):
    """使用 Roboflow API 下載 TACO Dataset（需要 API key）"""
    print("\n📦 下載 TACO Dataset...")
    print("   方法 1（推薦）：使用 Roboflow")
    print("   >> pip install roboflow")
    print("   >> python -c \"import roboflow; rf=roboflow.Roboflow(api_key='YOUR_KEY'); rf.workspace('taco-trash').project('taco-dataset').version(1).download('yolov8')\"")
    print()
    print("   方法 2：從 GitHub 手動下載")
    print("   >> git clone https://github.com/pedropro/TACO.git")
    print("   >> cd TACO && python download.py")
    print()

    # 建立示範資料結構
    setup_dataset_structure(output_dir)

    # 下載幾張示範圖
    demo_download_without_api(f"{output_dir}/images/train", count=10)
    demo_download_without_api(f"{output_dir}/images/val", count=3)


# ══════════════════════════════════════════════════════════════════════════════
# 主程式
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="廢棄物資料蒐集腳本")
    parser.add_argument("--gsv-key", default="",
                        help="Google Street View API Key")
    parser.add_argument("--epa-key", default="",
                        help="環保署 Open Data API Key")
    parser.add_argument("--max-images", type=int, default=200,
                        help="最多爬取影像數量")
    parser.add_argument("--output-dir", default="data/taiwan/raw",
                        help="原始影像輸出目錄")
    parser.add_argument("--headings", nargs="+", type=int,
                        default=[0, 90, 180, 270],
                        help="Street View 拍攝角度（度）")
    parser.add_argument("--skip-epa", action="store_true",
                        help="跳過環保署資料下載（使用預設座標）")
    parser.add_argument("--taco-only", action="store_true",
                        help="只下載 TACO，不爬取 Street View")
    args = parser.parse_args()

    print("=" * 60)
    print("🗑️  非法廢棄物棄置辨識系統 — 資料蒐集工具")
    print(f"   時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # 1. 下載 TACO
    download_taco()

    if args.taco_only:
        print("\n✅ 完成（--taco-only 模式）")
        return

    # 2. 取得環保署熱點座標
    df_hotspots = download_epa_hotspots(
        api_key=args.epa_key,
        limit=args.max_images
    )

    # 3. 爬取 Street View
    os.makedirs(args.output_dir, exist_ok=True)
    meta_records = []

    if not args.gsv_key:
        print("\n⚠️  未提供 Google Street View API Key")
        print("   請申請：https://developers.google.com/maps/documentation/streetview")
        print("   執行：python scripts/collect_data.py --gsv-key YOUR_KEY")
        demo_download_without_api(args.output_dir, count=30)
    else:
        print(f"\n📸 開始爬取 Street View 影像（最多 {args.max_images} 個座標）...")
        coords = df_hotspots[["lat", "lng"]].values.tolist()[:args.max_images]

        with tqdm(total=len(coords), desc="爬取進度") as pbar:
            for lat, lng in coords:
                imgs = fetch_streetview_image(
                    lat, lng,
                    api_key=args.gsv_key,
                    headings=args.headings
                )
                for img, meta in imgs:
                    fname = f"gsv_{lat:.4f}_{lng:.4f}_h{meta['heading']}.jpg"
                    save_path = os.path.join(args.output_dir, fname)
                    img.save(save_path, quality=90)
                    meta["filename"] = fname
                    meta_records.append(meta)
                pbar.update(1)

        # 儲存 metadata
        meta_df = pd.DataFrame(meta_records)
        meta_df.to_csv(os.path.join(args.output_dir, "metadata.csv"), index=False)
        print(f"\n✅ 完成！共爬取 {len(meta_records)} 張影像")

    # 4. 整理資料集結構
    setup_dataset_structure("data/taiwan")
    split_dataset(args.output_dir, "data/taiwan")

    print("\n" + "=" * 60)
    print("📋 下一步：標注影像")
    print("   1. 安裝 LabelImg：pip install labelImg")
    print("   2. 執行：labelImg data/taiwan/images/train data/labels.txt")
    print("   3. 選擇 YOLO 格式儲存")
    print("   或使用 Roboflow：https://app.roboflow.com/")
    print("=" * 60)


if __name__ == "__main__":
    main()
