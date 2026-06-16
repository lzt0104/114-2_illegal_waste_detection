"""
非法廢棄物棄置辨識系統 — AI 智慧查驗平台
執行方式：streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os, time, json, uuid
from pathlib import Path
from datetime import datetime

from utils import CAT_COLOR, CAT_COLOR_BGR, get_category, get_suggested_action

# ─── 頁面設定 ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="非法廢棄物棄置辨識系統",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
/* ══ 基礎重置 ══════════════════════════════════════════════════════════════ */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html, body, [class*="css"] {
    font-family: 'Microsoft JhengHei', 'PingFang TC', 'Noto Sans TC', sans-serif;
    font-size: 14px;
}
.stApp { background: #EAEEEA; }
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

/* ══ 側邊欄 ════════════════════════════════════════════════════════════════ */
[data-testid="stSidebar"] > div:first-child {
    background: #002818 !important;
    padding-top: .5rem;
}
[data-testid="stSidebar"] .stMarkdown h3,
[data-testid="stSidebar"] .stMarkdown strong { color: #FFFFFF !important; font-size: .82rem; letter-spacing: .06em; }
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stWidgetLabel p { color: #A8C8A8 !important; font-size: .79rem; }
/* 輸入框文字：多層 selector 確保覆蓋各版 Streamlit DOM 結構 */
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] .stTextInput input,
[data-testid="stSidebar"] .stNumberInput input,
[data-testid="stSidebar"] [data-baseweb="input"] input,
[data-testid="stSidebar"] [data-baseweb="base-input"] input,
[data-testid="stSidebar"] div[data-testid="stTextInput"] input,
[data-testid="stSidebar"] div[data-testid="stNumberInput"] input {
    background: rgba(255,255,255,.10) !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #FFFFFF !important;
    border: 1px solid rgba(255,255,255,.25) !important;
    border-radius: 3px !important;
    font-size: .82rem !important;
}
[data-testid="stSidebar"] input::placeholder,
[data-testid="stSidebar"] .stTextInput input::placeholder,
[data-testid="stSidebar"] .stNumberInput input::placeholder {
    color: rgba(255,255,255,.35) !important;
    -webkit-text-fill-color: rgba(255,255,255,.35) !important;
}
/* 輸入框外框容器也加深色背景，避免白底透出 */
[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-baseweb="base-input"] {
    background: rgba(255,255,255,.10) !important;
}
[data-testid="stSidebar"] .stNumberInput button {
    color: #A8C8A8 !important;
    border-color: rgba(255,255,255,.2) !important;
    background: rgba(255,255,255,.06) !important;
}
[data-testid="stSidebar"] .stSlider [data-testid="stSliderThumb"] { background: #4CAF50 !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.1) !important; margin: .6rem 0 !important; }
[data-testid="stSidebar"] .stSuccess > div { background: rgba(76,175,80,.2) !important; }
[data-testid="stSidebar"] .stWarning > div { background: rgba(255,152,0,.2) !important; }
[data-testid="stSidebar"] .stSuccess p,
[data-testid="stSidebar"] .stWarning p { color: #FFFFFF !important; }
[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] .stCaption p { color: #6A9E6A !important; font-size: .72rem !important; }
[data-testid="stSidebar"] a { color: #81C784 !important; font-size: .79rem; }

/* ══ 官方系統橫幅 ════════════════════════════════════════════════════════ */
.sys-header {
    background: linear-gradient(90deg, #002818 0%, #004C2F 55%, #005A37 100%);
    border-bottom: 3px solid #C5A028;
    padding: .7rem 1.8rem;
    display: flex;
    align-items: center;
    gap: 1.2rem;
}
.sys-header-emblem {
    width: 52px; height: 52px;
    background: rgba(197,160,40,.15);
    border: 2px solid rgba(197,160,40,.6);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.6rem;
    flex-shrink: 0;
}
.sys-header-text { flex: 1; }
.sys-header-dept  { font-size: .65rem; color: #81C784; letter-spacing: .14em; margin-bottom: .12rem; }
.sys-header-title { font-size: 1.25rem; font-weight: 900; color: #FFFFFF; letter-spacing: .04em; }
.sys-header-eng   { font-size: .65rem; color: #66BB6A; letter-spacing: .05em; margin-top: .1rem; }
.sys-header-meta  { display: flex; flex-direction: column; align-items: flex-end; gap: .3rem; flex-shrink: 0; }
.sys-badge {
    border: 1px solid rgba(197,160,40,.55);
    background: rgba(197,160,40,.1);
    border-radius: 2px;
    padding: .12rem .55rem;
    font-size: .62rem;
    color: #F0C040;
    letter-spacing: .07em;
    font-weight: 700;
    white-space: nowrap;
}
.sys-datetime { font-size: .64rem; color: #66BB6A; letter-spacing: .04em; }

/* ══ 狀態列 ═════════════════════════════════════════════════════════════ */
.status-bar {
    background: #001A10;
    border-bottom: 1px solid #1B3D1F;
    padding: .28rem 1.8rem;
    display: flex;
    align-items: center;
    gap: 1.6rem;
}
.status-item { display: flex; align-items: center; gap: .35rem; font-size: .67rem; color: #668866; }
.status-dot  { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.status-dot.ok   { background: #4CAF50; box-shadow: 0 0 5px #4CAF50; }
.status-dot.warn { background: #FFC107; }
.status-dot.err  { background: #F44336; }
.status-val { color: #A8C8A8; font-weight: 600; }
.status-spacer { flex: 1; }
.sys-id { font-size: .64rem; color: #446044; letter-spacing: .06em; }

/* ══ 主要內容區 ══════════════════════════════════════════════════════════ */
.main-wrap { padding: 1rem 1.6rem 2rem; }

/* ══ Tabs ════════════════════════════════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {
    background: #FFFFFF;
    border: 1px solid #B8C8B8;
    border-bottom: none;
    border-radius: 4px 4px 0 0;
    padding: 0;
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 0 !important;
    padding: .55rem 1.4rem !important;
    font-size: .83rem !important;
    font-weight: 600 !important;
    color: #444 !important;
    background: #FFFFFF !important;
    border-right: 1px solid #D8E8D8 !important;
    border-bottom: 3px solid transparent !important;
}
.stTabs [data-baseweb="tab"]:hover { background: #F0F7F0 !important; color: #004C2F !important; }
.stTabs [aria-selected="true"] {
    background: #004C2F !important;
    color: #FFFFFF !important;
    border-bottom-color: #C5A028 !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none !important; }

/* ══ 區段標頭 ════════════════════════════════════════════════════════════ */
.section-head {
    display: flex;
    align-items: center;
    gap: .5rem;
    font-size: .72rem;
    font-weight: 700;
    color: #004C2F;
    letter-spacing: .1em;
    border-bottom: 2px solid #004C2F;
    padding-bottom: .28rem;
    margin: .6rem 0 .8rem;
}
.section-head span.ico { font-size: .95rem; }

/* ══ 白色面板 ════════════════════════════════════════════════════════════ */
.panel {
    background: #FFFFFF;
    border: 1px solid #C8D8C8;
    border-top: 3px solid #004C2F;
    border-radius: 0 0 3px 3px;
    padding: 1.1rem 1.3rem;
    margin-bottom: .8rem;
}

/* ══ KPI 橫列 ════════════════════════════════════════════════════════════ */
.kpi-row { display: grid; gap: .6rem; margin: .5rem 0; }
.kpi-row.cols-4 { grid-template-columns: repeat(4, 1fr); }
.kpi-row.cols-2 { grid-template-columns: repeat(2, 1fr); }
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #C8D8C8;
    border-left: 4px solid #004C2F;
    border-radius: 2px;
    padding: .7rem 1rem;
}
.kpi-card.red  { border-left-color: #B71C1C; }
.kpi-card.gold { border-left-color: #C5A028; }
.kpi-v { font-size: 1.55rem; font-weight: 900; color: #002818; line-height: 1.05; }
.kpi-l { font-size: .68rem; color: #6B8068; margin-top: .18rem; letter-spacing: .03em; }
.kpi-d { font-size: .66rem; color: #2E7D32; font-weight: 700; margin-top: .1rem; }

/* ══ 警示橫幅 ════════════════════════════════════════════════════════════ */
.banner { border-radius: 2px; padding: .75rem 1.1rem; display: flex; align-items: center;
          gap: .55rem; margin: .5rem 0; border: 1px solid; font-size: .87rem; font-weight: 700; }
.bn-danger  { background: #FFF5F5; border-color: #FFCDD2; border-left: 4px solid #C62828; color: #B71C1C; }
.bn-success { background: #F1FAF3; border-color: #C8E6C9; border-left: 4px solid #2E7D32; color: #1B5E20; }
.bn-info    { background: #EFF6FF; border-color: #BBDEFB; border-left: 4px solid #1565C0; color: #0D47A1; }

/* ══ 偵測結果表格 ════════════════════════════════════════════════════════ */
.det-table { width: 100%; border-collapse: collapse; font-size: .82rem; margin: .4rem 0; }
.det-table thead tr { background: #002818; color: #FFFFFF; }
.det-table thead th { padding: .5rem .8rem; text-align: left; font-weight: 700;
                      font-size: .7rem; letter-spacing: .07em; white-space: nowrap; }
.det-table tbody tr { border-bottom: 1px solid #E8F0E8; transition: background .1s; }
.det-table tbody tr:hover { background: #F5FAF5; }
.det-table tbody td { padding: .55rem .8rem; color: #2A2A2A; vertical-align: middle; }
.det-cat-pill {
    display: inline-block;
    padding: .15rem .5rem;
    border-radius: 2px;
    font-size: .68rem;
    font-weight: 700;
    color: #FFFFFF;
    white-space: nowrap;
}
.conf-bar-outer { width: 70px; height: 6px; background: #E0E0E0; border-radius: 2px; display: inline-block; vertical-align: middle; margin-right: .4rem; }
.conf-bar-inner { height: 100%; border-radius: 2px; }

/* ══ 查驗記錄標頭 ═══════════════════════════════════════════════════════ */
.record-header {
    background: linear-gradient(90deg, #002818, #004C2F);
    color: #FFFFFF;
    border-radius: 3px 3px 0 0;
    padding: .65rem 1.1rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: .73rem;
}
.record-id   { font-weight: 900; letter-spacing: .06em; font-size: .8rem; }
.record-meta { color: #81C784; }
.record-body {
    border: 1px solid #C8D8C8;
    border-top: none;
    border-radius: 0 0 3px 3px;
    padding: .9rem 1.1rem;
    background: #FFFFFF;
    margin-bottom: .8rem;
}

/* ══ 上傳佔位框 ══════════════════════════════════════════════════════════ */
.upload-placeholder {
    border: 2px dashed #9DB89D;
    border-radius: 4px;
    background: #F8FAF8;
    text-align: center;
    padding: 2.2rem 1rem;
    color: #8BA88B;
    margin: .4rem 0 .8rem;
}
.upload-placeholder .ico  { font-size: 2rem; margin-bottom: .5rem; }
.upload-placeholder .txt  { font-size: .88rem; font-weight: 700; color: #3A6E3A; }
.upload-placeholder .sub  { font-size: .73rem; margin-top: .25rem; }

/* ══ 通報表單 ════════════════════════════════════════════════════════════ */
.form-label { font-size: .72rem; font-weight: 700; color: #004C2F;
              letter-spacing: .05em; margin-bottom: .25rem; }
.form-required { color: #C62828; }

/* ══ 響應式 ═════════════════════════════════════════════════════════════ */
@media (max-width: 720px) {
    .sys-header-meta { display: none; }
    .status-bar .status-item:nth-child(n+3) { display: none; }
    .kpi-row.cols-4 { grid-template-columns: repeat(2,1fr); }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ─── 工具函式 ─────────────────────────────────────────────────────────────────

def _iou(a: list, b: list) -> float:
    """計算兩個 bbox [x1,y1,x2,y2] 的 IoU"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0


def _nms_dets(dets: list[dict], iou_thr: float = 0.45) -> list[dict]:
    """簡易 NMS：去除重疊的重複偵測框"""
    dets = sorted(dets, key=lambda d: d["confidence"], reverse=True)
    keep = []
    for d in dets:
        if not any(_iou(d["bbox"], k["bbox"]) > iou_thr for k in keep):
            keep.append(d)
    return keep


def _extract_boxes(results, offset_x: int = 0, offset_y: int = 0) -> list[dict]:
    """從 YOLO results 提取偵測框，支援座標偏移（分塊用）"""
    dets = []
    for box in results.boxes:
        cls_name = results.names[int(box.cls)]
        cat = get_category(cls_name)
        if cat == "未分類":
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        dets.append({
            "class":      cls_name,
            "category":   cat,
            "confidence": round(float(box.conf), 3),
            "bbox":       [int(x1+offset_x), int(y1+offset_y),
                           int(x2+offset_x), int(y2+offset_y)],
        })
    return dets


def run_detection(model, img_bgr: np.ndarray, conf: float) -> list[dict]:
    h, w = img_bgr.shape[:2]

    # ── 大圖（任一邊 > 1500px）：分塊推論 + 全圖推論，最後 NMS 合併 ──
    if max(h, w) > 1500:
        all_dets: list[dict] = []

        # 1. 全圖低解析度（保留全局上下文）
        r_full = model(img_bgr, conf=conf, verbose=False, imgsz=1280)[0]
        all_dets.extend(_extract_boxes(r_full))

        # 2. 2×2 分塊，每塊 65% 寬高（20% 重疊），各以 1280 推論
        for row in range(2):
            for col in range(2):
                y1_ = int(row * h * 0.45)
                y2_ = min(h, y1_ + int(h * 0.65))
                x1_ = int(col * w * 0.45)
                x2_ = min(w, x1_ + int(w * 0.65))
                tile = img_bgr[y1_:y2_, x1_:x2_]
                if tile.size == 0:
                    continue
                r_tile = model(tile, conf=conf, verbose=False, imgsz=1280)[0]
                all_dets.extend(_extract_boxes(r_tile, offset_x=x1_, offset_y=y1_))

        return _nms_dets(all_dets)

    # ── 一般大小：單次推論 + TTA ──
    imgsz = 1280 if max(h, w) >= 800 else 960
    results = model(img_bgr, conf=conf, verbose=False,
                    imgsz=imgsz, augment=True, iou=0.45)[0]
    return _nms_dets(_extract_boxes(results))


def draw_detections(img_bgr: np.ndarray, dets: list[dict]) -> np.ndarray:
    img = img_bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        bgr = CAT_COLOR_BGR.get(d["category"], (149, 165, 166))
        cv2.rectangle(img, (x1, y1), (x2, y2), bgr, 2)
        lbl = f"{d['class']} {d['confidence']:.0%}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, .52, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), bgr, -1)
        cv2.putText(img, lbl, (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def kpi(items, cols=4):
    row = f'<div class="kpi-row cols-{cols}">'
    for it in items:
        v, l = it[0], it[1]
        d   = it[2] if len(it) > 2 else ""
        cls = it[3] if len(it) > 3 else ""
        row += f"""<div class="kpi-card {cls}">
  <div class="kpi-v">{v}</div>
  <div class="kpi-l">{l}</div>
  {"<div class='kpi-d'>"+d+"</div>" if d else ""}
</div>"""
    row += "</div>"
    st.markdown(row, unsafe_allow_html=True)


def det_table(dets: list[dict]):
    cat_colors = {
        "民生垃圾":   "#D32F2F",
        "有害廢棄物": "#6A1B9A",
        "大型廢棄物": "#1565C0",
        "營建廢料":   "#E65100",
    }
    rows = ""
    for i, d in enumerate(dets, 1):
        cc = cat_colors.get(d["category"], "#455A64")
        pct = int(d["confidence"] * 100)
        rows += f"""<tr>
  <td style="text-align:center;color:#888;font-size:.7rem">{i:02d}</td>
  <td><strong>{d['class']}</strong></td>
  <td><span class="det-cat-pill" style="background:{cc}">{d['category']}</span></td>
  <td>
    <span class="conf-bar-outer"><span class="conf-bar-inner" style="width:{pct}%;background:{cc}"></span></span>
    <strong style="color:{cc}">{pct}%</strong>
  </td>
  <td style="font-size:.7rem;color:#666">{d['bbox'][0]},{d['bbox'][1]} – {d['bbox'][2]},{d['bbox'][3]}</td>
</tr>"""
    html = f"""<table class="det-table">
<thead><tr>
  <th>#</th><th>類別名稱</th><th>廢棄物大類</th><th>信心度</th><th>邊界框座標</th>
</tr></thead>
<tbody>{rows}</tbody>
</table>"""
    st.markdown(html, unsafe_allow_html=True)


def banner(msg, kind="info"):
    cls = {"danger": "bn-danger", "success": "bn-success", "info": "bn-info"}.get(kind, "bn-info")
    icon = {"danger": "⚠️", "success": "✅", "info": "ℹ️"}.get(kind, "ℹ️")
    st.markdown(f'<div class="banner {cls}">{icon} {msg}</div>', unsafe_allow_html=True)


def section(icon, title):
    st.markdown(f'<div class="section-head"><span class="ico">{icon}</span>{title}</div>',
                unsafe_allow_html=True)


def gen_report(dets, location, case_id, operator):
    cats: dict[str, list] = {}
    for d in dets:
        cats.setdefault(d["category"], []).append(d["class"])
    return {
        "case_id":               case_id,
        "operator":              operator,
        "report_time":           datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "location":              location,
        "illegal_dump_detected": len(dets) > 0,
        "total_items":           len(dets),
        "waste_categories":      cats,
        "detections":            dets,
        "suggested_action":      get_suggested_action(len(dets)),
        "model_version":         "YOLOv8m-TaiwanWaste-v1",
    }


@st.cache_resource(show_spinner="模型初始化中，請稍候…")
def load_model(path: str):
    from ultralytics import YOLO
    if os.path.exists(path):
        return YOLO(path), Path(path).name, True
    return YOLO("yolov8m.pt"), "yolov8m.pt (COCO Pretrain)", False


# ─── Session state ────────────────────────────────────────────────────────────
_defaults = dict(conf_thr=0.25, lat=23.6978, lng=120.9605,
                 loc_name="雲林縣斗六市", operator="查驗人員")
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─── 側邊欄 ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ 系統設定")
    model_path = st.text_input("模型檔案路徑", "models/best2.pt",
                               help="自訂訓練模型路徑（best2.pt 為 TACO 微調版本）")
    model, model_name, model_ok = load_model(model_path)
    if model_ok:
        st.success(f"✅ {model_name}")
    else:
        st.warning("⚠️ 使用預訓練 COCO 模型")
        st.caption("請先執行 train.py 完成微調訓練")

    st.session_state.conf_thr = st.slider(
        "辨識信心度門檻", 0.10, 0.90, st.session_state.conf_thr, 0.05,
        help="0.25 為建議預設值（過高會漏偵測）",
    )
    st.markdown("---")
    st.markdown("### 👤 操作員資訊")
    st.session_state.operator = st.text_input(
        "操作員姓名", st.session_state.operator)
    st.markdown("---")
    st.markdown("### 📍 查驗地點")
    st.session_state.lat = st.number_input(
        "緯度 (WGS84)", value=st.session_state.lat, format="%.4f",
        min_value=-90.0, max_value=90.0)
    st.session_state.lng = st.number_input(
        "經度 (WGS84)", value=st.session_state.lng, format="%.4f",
        min_value=-180.0, max_value=180.0)
    st.session_state.loc_name = st.text_input(
        "地點名稱", st.session_state.loc_name)
    maps_url = f"https://maps.google.com/?q={st.session_state.lat},{st.session_state.lng}"
    st.markdown(f"[📍 在 Google Maps 檢視]({maps_url})")
    st.markdown("---")
    st.caption("非法廢棄物棄置辨識系統 v1.0")
    st.caption("雲林科技大學 · 環境部委辦計畫")


# ─── 官方系統橫幅 ─────────────────────────────────────────────────────────────
now = datetime.now()
st.markdown(f"""
<div class="sys-header">
  <div class="sys-header-emblem">🏛️</div>
  <div class="sys-header-text">
    <div class="sys-header-dept">MINISTRY OF ENVIRONMENT, R.O.C. &nbsp;·&nbsp; AI WASTE INSPECTION PLATFORM</div>
    <div class="sys-header-title">非法廢棄物棄置辨識系統</div>
    <div class="sys-header-eng">Illegal Waste Dumping Detection &amp; Reporting System &nbsp;·&nbsp; Powered by YOLOv8 Transfer Learning</div>
  </div>
  <div class="sys-header-meta">
    <span class="sys-badge">YOLOv8-MEDIUM</span>
    <span class="sys-badge">TACO + 台灣場景</span>
    <span class="sys-datetime">系統時間 {now.strftime('%Y/%m/%d %H:%M')}</span>
  </div>
</div>
""", unsafe_allow_html=True)

# 狀態列
model_dot   = "ok" if model_ok  else "warn"
model_label = model_name if model_ok else "COCO 預訓練"
case_prefix = f"WD-{now.strftime('%Y%m%d')}"
st.markdown(f"""
<div class="status-bar">
  <div class="status-item">
    <div class="status-dot {model_dot}"></div>
    <span>辨識模型</span><span class="status-val">{model_label}</span>
  </div>
  <div class="status-item">
    <div class="status-dot ok"></div>
    <span>系統狀態</span><span class="status-val">正常運作</span>
  </div>
  <div class="status-item">
    <div class="status-dot ok"></div>
    <span>信心度門檻</span><span class="status-val">{st.session_state.conf_thr:.0%}</span>
  </div>
  <div class="status-item">
    <div class="status-dot ok"></div>
    <span>操作員</span><span class="status-val">{st.session_state.operator}</span>
  </div>
  <div class="status-spacer"></div>
  <div class="sys-id">案件前綴碼：{case_prefix}-XXXX</div>
</div>
""", unsafe_allow_html=True)

# ─── 主要內容 ─────────────────────────────────────────────────────────────────
st.markdown('<div class="main-wrap">', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "📷  影像查驗",
    "📸  即時攝影機查驗",
    "📋  通報管理",
])


# ══ TAB1：影像查驗 ═════════════════════════════════════════════════════════════
with tab1:
    col_img, col_res = st.columns([1, 1], gap="large")

    with col_img:
        section("📂", "上傳待查驗影像")
        uploaded = st.file_uploader(
            "upload_img", type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )
        if not uploaded:
            st.markdown("""
<div class="upload-placeholder">
  <div class="ico">📁</div>
  <div class="txt">點擊選擇影像，或直接拖曳至此</div>
  <div class="sub">支援格式：JPG · PNG · WEBP</div>
</div>""", unsafe_allow_html=True)

    # ── 有上傳影像 ──
    if uploaded:
        try:
            img_pil = Image.open(uploaded).convert("RGB")
        except Exception:
            st.error("❌ 無法開啟影像，請確認檔案格式。")
            st.stop()

        with col_img:
            st.image(img_pil,
                     caption=f"原始影像 — {uploaded.name} ({img_pil.width}×{img_pil.height})",
                     use_container_width=True)

        # 執行推論
        with col_res:
            section("🔬", "AI 辨識結果")
            prog = st.progress(0, text="系統初始化…")
            t0 = time.time()
            img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
            prog.progress(25, text="影像預處理…")
            dets = run_detection(model, img_bgr, st.session_state.conf_thr)
            prog.progress(75, text="繪製標注框…")
            ann_rgb = cv2.cvtColor(draw_detections(img_bgr, dets), cv2.COLOR_BGR2RGB)
            elapsed = time.time() - t0
            prog.progress(100, text="辨識完成")
            time.sleep(0.1); prog.empty()

            st.image(ann_rgb,
                     caption=f"標注影像 — 推論時間 {elapsed:.2f}s",
                     use_container_width=True)

        # 案件資訊列
        case_id = f"WD-{now.strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        st.markdown(f"""
<div class="record-header">
  <span>📋 查驗紀錄</span>
  <span class="record-id">{case_id}</span>
  <span class="record-meta">{now.strftime('%Y/%m/%d %H:%M:%S')} &nbsp;·&nbsp; {st.session_state.operator} &nbsp;·&nbsp; {st.session_state.loc_name}</span>
</div>
<div class="record-body" style="display:none"></div>
""", unsafe_allow_html=True)

        kpi([
            (len(dets),                                 "偵測廢棄物項目",  "",  "red" if dets else ""),
            (f"{elapsed:.2f} s",                        "模型推論時間"),
            (f"{img_pil.width}×{img_pil.height}",       "影像解析度"),
            (f"{st.session_state.conf_thr:.0%}",         "信心度門檻"),
        ], cols=4)

        if dets:
            banner("偵測到非法棄置廢棄物，建議立即通報主管機關環保局。", "danger")
            section("🗂️", "偵測清單")
            det_table(dets)

            loc = {
                "name":        st.session_state.loc_name,
                "lat":         st.session_state.lat,
                "lng":         st.session_state.lng,
                "google_maps": f"https://maps.google.com/?q={st.session_state.lat},{st.session_state.lng}",
            }
            report = gen_report(dets, loc, case_id, st.session_state.operator)
            dl_col1, dl_col2 = st.columns([1, 3])
            with dl_col1:
                st.download_button(
                    "📥 下載查驗報告 JSON",
                    data=json.dumps(report, ensure_ascii=False, indent=2),
                    file_name=f"{case_id}.json",
                    mime="application/json",
                    use_container_width=True,
                )
        else:
            banner("本次查驗影像未偵測到非法棄置廢棄物，環境狀況良好。", "success")
            if not model_ok:
                banner("目前使用 COCO 預訓練模型，廢棄物辨識精度較低。建議完成 train.py 微調訓練後再行查驗。", "info")

    else:
        with col_res:
            section("🔬", "AI 辨識結果")
            st.markdown("""
<div class="upload-placeholder" style="border-color:#C0C8C0;background:#F8FAF8;">
  <div class="ico" style="filter:grayscale(1)">🖼️</div>
  <div class="txt" style="color:#8A9E8A">等待影像上傳</div>
  <div class="sub">上傳影像後系統自動執行 AI 辨識</div>
</div>""", unsafe_allow_html=True)


# ══ TAB2：即時攝影機 ════════════════════════════════════════════════════════════
with tab2:
    section("📸", "即時攝影機查驗")
    st.caption("本功能支援電腦 Webcam 及行動裝置前後置相機。拍攝現場影像後，系統即時執行 AI 廢棄物辨識。")

    cam_col1, cam_col2 = st.columns([1, 1], gap="large")

    with cam_col1:
        cam_img = st.camera_input("拍攝現場影像", label_visibility="collapsed")

    if cam_img:
        try:
            cam_pil = Image.open(cam_img).convert("RGB")
        except Exception:
            st.error("❌ 無法讀取相機影像"); st.stop()

        with cam_col1:
            st.image(cam_pil, caption="拍攝影像", use_container_width=True)

        with cam_col2:
            section("🔬", "即時辨識結果")
            with st.spinner("AI 辨識中（高精度模式，約 3-8 秒）…"):
                t0 = time.time()
                cam_bgr  = cv2.cvtColor(np.array(cam_pil), cv2.COLOR_RGB2BGR)
                cam_dets = run_detection(model, cam_bgr, st.session_state.conf_thr)
                cam_elapsed = time.time() - t0
            cam_ann = cv2.cvtColor(draw_detections(cam_bgr, cam_dets), cv2.COLOR_BGR2RGB)
            st.image(cam_ann,
                     caption=f"標注影像 — 推論時間 {cam_elapsed:.2f}s",
                     use_container_width=True)

        cam_case = f"WD-{now.strftime('%Y%m%d')}-CAM-{uuid.uuid4().hex[:6].upper()}"
        kpi([
            (len(cam_dets),          "偵測廢棄物項目",  "", "red" if cam_dets else ""),
            (f"{cam_elapsed:.2f} s", "模型推論時間"),
            (cam_case,               "案件編號"),
        ], cols=3)

        if cam_dets:
            banner("偵測到非法棄置廢棄物，建議立即通報主管機關。", "danger")
            section("🗂️", "偵測清單")
            det_table(cam_dets)
            loc = {
                "name":        st.session_state.loc_name,
                "lat":         st.session_state.lat,
                "lng":         st.session_state.lng,
                "google_maps": f"https://maps.google.com/?q={st.session_state.lat},{st.session_state.lng}",
            }
            cam_report = gen_report(cam_dets, loc, cam_case, st.session_state.operator)
            st.download_button(
                "📥 下載即時查驗報告",
                data=json.dumps(cam_report, ensure_ascii=False, indent=2),
                file_name=f"{cam_case}.json",
                mime="application/json",
            )
        else:
            banner("本次拍攝影像未偵測到非法棄置廢棄物。", "success")
    else:
        with cam_col2:
            section("🔬", "即時辨識結果")
            st.markdown("""
<div class="upload-placeholder" style="border-color:#C0C8C0;background:#F8FAF8;">
  <div class="ico" style="filter:grayscale(1)">📷</div>
  <div class="txt" style="color:#8A9E8A">等待拍攝</div>
  <div class="sub">點擊左側相機按鈕拍攝現場影像</div>
</div>""", unsafe_allow_html=True)

    st.markdown("---")
    with st.expander("📖 遠端攝影機 / RTSP 串流部署方式"):
        st.code("""# 部署至監控攝影機或 RTSP 串流
import cv2
from ultralytics import YOLO
from utils import get_category

model = YOLO("models/waste_detector.pt")
cap = cv2.VideoCapture("rtsp://192.168.1.100:554/stream")  # 或填入 0 使用本機攝影機

while True:
    ret, frame = cap.read()
    if not ret: break

    results = model(frame, conf=0.35, verbose=False)[0]
    annotated = results.plot()
    cv2.imshow("非法廢棄物辨識系統", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()""", language="python")


# ══ TAB3：通報管理 ═════════════════════════════════════════════════════════════
with tab3:
    section("📋", "廢棄物非法棄置通報表單")
    st.caption("依現場勘查情況填寫以下欄位，系統自動產生符合環保局通報格式之 JSON 通報單，可直接下載存檔或串接 API 送出。")

    st.markdown("---")
    f1, f2, f3 = st.columns([1, 1, 1], gap="large")

    with f1:
        section("👤", "通報人資訊")
        reporter_name = st.text_input(
            "通報人姓名／單位 *", st.session_state.operator, key="rpt_name")
        reporter_id   = st.text_input("身份識別碼（員工編號）", "AI-SYS-001")
        reporter_tel  = st.text_input("聯絡電話", "")

    with f2:
        section("📍", "棄置地點資訊")
        r_loc  = st.text_input("地點名稱 *", value=st.session_state.loc_name, key="rpt_loc")
        r_addr = st.text_input("詳細地址", "")
        r_lat  = st.number_input("緯度 (WGS84)", value=st.session_state.lat,
                                  format="%.6f", min_value=-90.0, max_value=90.0, key="rpt_lat")
        r_lng  = st.number_input("經度 (WGS84)", value=st.session_state.lng,
                                  format="%.6f", min_value=-180.0, max_value=180.0, key="rpt_lng")
        st.markdown(
            f"[🗺️ 在地圖上確認位置](https://maps.google.com/?q={r_lat},{r_lng})")

    with f3:
        section("🗑️", "廢棄物狀況")
        w_types  = st.multiselect(
            "廢棄物種類（可複選）*",
            ["民生垃圾", "營建廢料", "大型廢棄物", "有害廢棄物"],
            default=["民生垃圾"])
        severity = st.select_slider(
            "嚴重程度評估 *",
            options=["輕微", "中等", "嚴重", "緊急"], value="中等")
        area_m2  = st.number_input("估計棄置面積（㎡）", min_value=0.0, value=0.0, step=0.5)
        notes    = st.text_area("現場備註", height=80)

    st.markdown("---")

    # 通報單預覽
    report_case = f"WD-{now.strftime('%Y%m%d')}-RPT-{uuid.uuid4().hex[:6].upper()}"
    rpt_data = {
        "case_id":         report_case,
        "reporter": {
            "name":        reporter_name,
            "id":          reporter_id,
            "tel":         reporter_tel,
        },
        "timestamp":       now.isoformat(),
        "location": {
            "description": r_loc,
            "address":     r_addr,
            "lat":         r_lat,
            "lng":         r_lng,
            "google_maps": f"https://maps.google.com/?q={r_lat},{r_lng}",
        },
        "waste_info": {
            "categories":  w_types,
            "severity":    severity,
            "area_m2":     area_m2,
        },
        "ai_assisted":     True,
        "model_version":   "YOLOv8m-TaiwanWaste-v1",
        "notes":           notes,
        "suggested_action": get_suggested_action(len(w_types)),
    }

    prev_col, btn_col = st.columns([2, 1], gap="large")

    with prev_col:
        section("📄", "通報單預覽")
        st.json(rpt_data)

    with btn_col:
        section("📤", "送出 / 下載")
        st.markdown(f"""
<div class="kpi-card gold" style="margin-bottom:.7rem">
  <div class="kpi-v" style="font-size:1rem">{report_case}</div>
  <div class="kpi-l">本次通報案件編號</div>
</div>""", unsafe_allow_html=True)

        if st.button("📤 送出通報（模擬）", type="primary", use_container_width=True):
            with st.spinner("傳送至主管機關…"):
                time.sleep(1.0)
            banner(f"通報成功！案件編號：{report_case}", "success")

        st.download_button(
            "📥 下載通報單 JSON",
            data=json.dumps(rpt_data, ensure_ascii=False, indent=2),
            file_name=f"{report_case}.json",
            mime="application/json",
            use_container_width=True,
        )
        st.markdown("---")
        st.caption("通報單下載後可直接提交環保局，或透過 POST /detect API 自動串接。")

st.markdown("</div>", unsafe_allow_html=True)
