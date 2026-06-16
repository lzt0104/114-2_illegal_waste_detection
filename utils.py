"""
utils.py — 共用常數與工具函式
類別名稱依據 best2.pt 模型實際輸出（58 類）完整建立。
"""

WASTE_CATEGORY_MAP: dict[str, str] = {
    # ── best2.pt 模型實際輸出類別（58 類）─────────────────────────────────────
    "Aerosol":                    "民生垃圾",
    "Aluminium blister pack":     "民生垃圾",
    "Aluminium foil":             "民生垃圾",
    "Battery":                    "有害廢棄物",
    "Broken glass":               "大型廢棄物",
    "Carded blister pack":        "民生垃圾",
    "Cigarette":                  "民生垃圾",
    "Clear plastic bottle":       "民生垃圾",
    "Corrugated carton":          "民生垃圾",
    "Crisp packet":               "民生垃圾",
    "Disposable food container":  "民生垃圾",
    "Disposable plastic cup":     "民生垃圾",
    "Drink can":                  "民生垃圾",
    "Drink carton":               "民生垃圾",
    "Egg carton":                 "民生垃圾",
    "Foam cup":                   "民生垃圾",
    "Foam food container":        "民生垃圾",
    "Food Can":                   "民生垃圾",
    "Food waste":                 "民生垃圾",
    "Garbage bag":                "民生垃圾",
    "Glass bottle":               "民生垃圾",
    "Glass cup":                  "民生垃圾",
    "Glass jar":                  "民生垃圾",
    "Magazine paper":             "民生垃圾",
    "Meal carton":                "民生垃圾",
    "Metal bottle cap":           "民生垃圾",
    "Metal lid":                  "民生垃圾",
    "Normal paper":               "民生垃圾",
    "Other carton":               "民生垃圾",
    "Other plastic":              "民生垃圾",
    "Other plastic bottle":       "民生垃圾",
    "Other plastic container":    "民生垃圾",
    "Other plastic cup":          "民生垃圾",
    "Other plastic wrapper":      "民生垃圾",
    "Paper bag":                  "民生垃圾",
    "Paper cup":                  "民生垃圾",
    "Paper straw":                "民生垃圾",
    "Pizza box":                  "民生垃圾",
    "Plastic bottle cap":         "民生垃圾",
    "Plastic film":               "民生垃圾",
    "Plastic glooves":            "民生垃圾",
    "Plastic lid":                "民生垃圾",
    "Plastic straw":              "民生垃圾",
    "Plastic utensils":           "民生垃圾",
    "Polypropylene bag":          "民生垃圾",
    "Pop tab":                    "民生垃圾",
    "Scrap metal":                "有害廢棄物",
    "Shoe":                       "大型廢棄物",
    "Single-use carrier bag":     "民生垃圾",
    "Six pack rings":             "民生垃圾",
    "Spread tub":                 "民生垃圾",
    "Squeezable tube":            "民生垃圾",
    "Styrofoam piece":            "民生垃圾",
    "Tissues":                    "民生垃圾",
    "Toilet tube":                "民生垃圾",
    "Tupperware":                 "民生垃圾",
    "Unlabeled litter":           "民生垃圾",
    "Wrapping paper":             "民生垃圾",
    # ── 舊版模型相容 ────────────────────────────────────────────────────────
    "Bottle":                     "民生垃圾",
    "Bottle cap":                 "民生垃圾",
    "Can":                        "民生垃圾",
    "Carton":                     "民生垃圾",
    "Cup":                        "民生垃圾",
    "Lid":                        "民生垃圾",
    "Straw":                      "民生垃圾",
    "Other plastic container":    "民生垃圾",
    "Plastic bag & wrapper":      "民生垃圾",
    "Plastic container":          "民生垃圾",
    "Chemical bottle":            "有害廢棄物",
    "Oil drum":                   "有害廢棄物",
    "Electronic waste":           "有害廢棄物",
    "Tire":                       "大型廢棄物",
    "Rope & strings":             "大型廢棄物",
    "Brick":                      "營建廢料",
    "Concrete debris":            "營建廢料",
    "Asbestos sheet":             "營建廢料",
    # ── COCO pretrain fallback ────────────────────────────────────────────
    "bottle":       "民生垃圾",
    "wine glass":   "民生垃圾",
    "cup":          "民生垃圾",
    "bowl":         "民生垃圾",
    "banana":       "民生垃圾",
    "apple":        "民生垃圾",
    "orange":       "民生垃圾",
    "sandwich":     "民生垃圾",
    "hot dog":      "民生垃圾",
    "pizza":        "民生垃圾",
    "donut":        "民生垃圾",
    "cake":         "民生垃圾",
    "umbrella":     "民生垃圾",
    "handbag":      "民生垃圾",
    "backpack":     "大型廢棄物",
    "suitcase":     "大型廢棄物",
    "chair":        "大型廢棄物",
    "couch":        "大型廢棄物",
    "bed":          "大型廢棄物",
    "dining table": "大型廢棄物",
    "toilet":       "大型廢棄物",
    "tv":           "有害廢棄物",
    "laptop":       "有害廢棄物",
    "cell phone":   "有害廢棄物",
    "microwave":    "大型廢棄物",
    "oven":         "大型廢棄物",
    "refrigerator": "大型廢棄物",
    "vase":         "民生垃圾",
    "book":         "民生垃圾",
    "scissors":     "有害廢棄物",
}

CAT_COLOR: dict[str, str] = {
    "民生垃圾":   "#E53935",
    "營建廢料":   "#FB8C00",
    "大型廢棄物": "#5E35B1",
    "有害廢棄物": "#C62828",
    "未分類":     "#78909C",
}

CAT_COLOR_BGR: dict[str, tuple[int, int, int]] = {
    cat: (int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16))
    for cat, h in CAT_COLOR.items()
}

_NORMALIZED_MAP: dict[str, str] = {
    k.lower().replace("_", " ").strip(): v
    for k, v in WASTE_CATEGORY_MAP.items()
}

_NON_WASTE = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "skis", "snowboard", "frisbee",
}


def get_category(class_name: str) -> str:
    if class_name in WASTE_CATEGORY_MAP:
        return WASTE_CATEGORY_MAP[class_name]
    norm = class_name.lower().replace("_", " ").strip()
    if norm in _NORMALIZED_MAP:
        return _NORMALIZED_MAP[norm]
    if norm in _NON_WASTE:
        return "未分類"
    return "民生垃圾"   # 未知類別預設視為廢棄物


def get_suggested_action(n_detections: int) -> str:
    if n_detections == 0:
        return "無需處理"
    elif n_detections <= 2:
        return "記錄並排程定期清理"
    elif n_detections <= 5:
        return "優先清理，建議本週處理"
    else:
        return "立即通報環保局緊急清除"


WASTE_CLASSES: list[str] = sorted(
    {k for k in WASTE_CATEGORY_MAP if k[0].isupper()}
)


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))
