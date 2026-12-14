"""MealRadar 實測模式：中央大學後門與校內的真實店家。

和示範模式（core.py，虛構店家＋模擬銷售資料）分開，資料放在 data/trial/：
- stores.csv     店家與每週營業時間
- menu.csv       菜單草稿與飲食標註（含推測，價格可能過時）
- baseline.csv   沒人回報時的人潮推估（Google 地圖熱門時段＋經驗）
- sellout.csv    「通常幾點賣完」的經驗推估
- reports.csv    真實回報（實測時寫入，不進 git）
- demo_reports.csv  示範時間用的回報（python trial.py 重新產生）

等候時間的來源優先順序：顧客回報（30 分鐘內）→ 歷史推估 → 沒有資料。
"""
from __future__ import annotations

import csv
import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

TRIAL_DIR = Path(__file__).parent / "data" / "trial"
PHOTO_DIR = TRIAL_DIR / "photos"
TZ = ZoneInfo("Asia/Taipei")
TIME_FMT = "%Y-%m-%d %H:%M"
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
WEEKDAY_LABELS = "一二三四五六日"

STORE_TYPE_LABELS = {"convenience": "便利商店", "restaurant": "餐廳", "brunch": "早午餐", "buffet": "自助餐"}
# 每位排隊客人大約要等幾分鐘（推估值）：便利商店結帳快；餐廳要等空位
SERVICE_MINUTES = {"convenience": 0.5, "brunch": 1.5, "buffet": 1.0, "restaurant": 2.0}

CROWD_LABELS = {"none": "不用排", "short": "排 1–5 人", "medium": "排 6–10 人", "long": "超過 10 人"}
CROWD_PEOPLE = {"none": 0, "short": 3, "medium": 8, "long": 12}
CROWD_ICONS = {"none": "🟢", "short": "🟡", "medium": "🟠", "long": "🔴"}

SHELVES = {"bento": "便當", "onigiri": "飯糰", "bread": "麵包三明治", "noodle": "麵類", "salad": "沙拉輕食"}
# 便利商店各貨架常見價格帶（元，推估）：找吃的用最低價判斷預算
SHELF_PRICES = {"bento": (69, 129), "onigiri": (25, 49), "bread": (30, 69), "noodle": (59, 99), "salad": (39, 89)}
SHELF_LABELS = {"plenty": "還很多", "few": "剩幾個", "empty": "空了"}
SHELF_ICONS = {"plenty": "🟢", "few": "🟡", "empty": "🔴"}
SHELF_SEVERITY = {"plenty": 0, "few": 1, "empty": 2}

STOCK_LABELS = {"plenty": "還有", "low": "快沒了", "sold_out": "賣完了"}
STOCK_ICONS = {"plenty": "🟢", "low": "🟡", "sold_out": "🔴"}
STOCK_SEVERITY = {"plenty": 0, "low": 1, "sold_out": 2}

REPORT_VALUES = {"crowd": set(CROWD_LABELS), "shelf": set(SHELF_LABELS), "stock": set(STOCK_LABELS)}
REPORT_COLUMNS = ["reported_at", "session_id", "store_id", "target", "kind", "value", "people", "photo"]

REPORT_HALF_LIFE = 15   # 每 15 分鐘權重減半
REPORT_MAX_AGE = 30     # 30 分鐘後失效
REPORT_COOLDOWN = 5     # 同一人同一項目 5 分鐘內只算一次
CONFIRM_REPORTERS = 2   # 2 人以上回報賣完才算確定
NEAR_SELLOUT_MIN = 20   # 距離「通常賣完時間」20 分鐘內就提醒
PHOTO_MAX_AGE = 30      # 照片 30 分鐘後刪除

DIET_OPTIONS = {"nopork": "不吃豬", "nobeef": "不吃牛", "lacto": "蛋奶素", "vegan": "全素", "nospicy": "不吃辣"}


# ---------------------------------------------------------------------------
# 營業時間
# ---------------------------------------------------------------------------

def parse_hours(text: str) -> list[tuple[time, time]]:
    """「11:00-14:00 16:00-20:40」→ 時段清單；「24h」→ 整天；空白＝公休。結束早於開始代表跨午夜。"""
    text = str(text).strip()
    if not text:
        return []
    if text.lower() == "24h":
        return [(time(0, 0), time(23, 59, 59))]
    spans = []
    for part in text.split():
        m = re.fullmatch(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})", part)
        if not m:
            raise ValueError(f"營業時間格式錯誤：{part!r}（應為 HH:MM-HH:MM）")
        h1, m1, h2, m2 = map(int, m.groups())
        spans.append((time(h1, m1), time(h2 % 24, m2)))
    return spans


def _in_span(t: time, start: time, end: time) -> bool:
    if start <= end:
        return start <= t < end or (end == time(23, 59, 59) and t >= start)
    return t >= start or t < end  # 跨午夜


def open_status(store: pd.Series | dict, now: datetime) -> tuple[str, str]:
    """回傳 (狀態, 說明)。狀態：open／closed_today（今日公休）／closed（未營業）。"""
    today = parse_hours(store[WEEKDAYS[now.weekday()]])
    yesterday = parse_hours(store[WEEKDAYS[(now.weekday() - 1) % 7]])
    t = now.time()
    # 前一天跨午夜的營業時段（例如 07:00-01:00 的凌晨部分）
    if any(s > e and t < e for s, e in yesterday):
        return "open", "營業中"
    if not today:
        return "closed_today", "今日公休"
    for s, e in today:
        if _in_span(t, s, e):
            if e == time(23, 59, 59) and s == time(0, 0):
                return "open", "24 小時營業"
            return "open", f"營業到 {e:%H:%M}"
    later = [s for s, _ in today if s > t]
    if later:
        return "closed", f"{min(later):%H:%M} 開始營業"
    return "closed", "今天已打烊"


# ---------------------------------------------------------------------------
# 資料讀取
# ---------------------------------------------------------------------------

def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in columns:
        if c not in df.columns:
            df[c] = ""
    return df[columns]


STORE_COLUMNS = ["store_id", "store_name", "store_type", "area", "location", *WEEKDAYS, "note"]
MENU_COLUMNS = ["item_id", "store_id", "item_name", "price", "pork", "beef", "veg", "spicy", "popular",
                "inferred", "note"]
BASELINE_COLUMNS = ["store_id", "weekday", "time_slot", "level", "source"]
SELLOUT_COLUMNS = ["store_id", "target", "usual_time", "source"]


@dataclass
class TrialData:
    stores: pd.DataFrame
    menu: pd.DataFrame
    baseline: pd.DataFrame
    sellout: pd.DataFrame
    reports: pd.DataFrame
    errors: list[str] = field(default_factory=list)


def validate_reports(df: pd.DataFrame, stores: pd.DataFrame, menu: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    store_ids = set(stores["store_id"])
    item_store = dict(zip(menu["item_id"], menu["store_id"]))
    rows, errors = [], []
    for i, r in df.iterrows():
        try:
            at = datetime.strptime(str(r["reported_at"]).strip(), TIME_FMT)
            kind, value, sid = r["kind"], r["value"], r["store_id"]
            if kind not in REPORT_VALUES or value not in REPORT_VALUES[kind]:
                raise ValueError(f"回報內容不正確：{kind}/{value}")
            if sid not in store_ids:
                raise ValueError(f"對應不到店家：{sid!r}")
            if kind == "shelf" and r["target"] not in SHELVES:
                raise ValueError(f"未知的貨架類別：{r['target']!r}")
            if kind == "stock" and item_store.get(r["target"]) != sid:
                raise ValueError(f"餐點 {r['target']!r} 不屬於 {sid}")
            people = pd.to_numeric(r["people"], errors="coerce")
            rows.append({"reported_at": at, "session_id": r["session_id"], "store_id": sid,
                         "target": r["target"] if kind != "crowd" else "", "kind": kind, "value": value,
                         "people": people, "photo": r["photo"]})
        except ValueError as e:
            errors.append(f"回報第 {i + 2} 列：{e}")
    out = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    out["people"] = pd.to_numeric(out["people"], errors="coerce")
    return out, errors


def load_trial(reports_file: str = "reports.csv", data_dir: Path = TRIAL_DIR) -> TrialData:
    errors: list[str] = []
    stores = _read(data_dir / "stores.csv", STORE_COLUMNS)
    for _, s in stores.iterrows():
        for d in WEEKDAYS:
            try:
                parse_hours(s[d])
            except ValueError as e:
                errors.append(f"{s['store_name']}：{e}")
    menu = _read(data_dir / "menu.csv", MENU_COLUMNS)
    baseline = _read(data_dir / "baseline.csv", BASELINE_COLUMNS)
    sellout = _read(data_dir / "sellout.csv", SELLOUT_COLUMNS)
    raw = _read(data_dir / reports_file, REPORT_COLUMNS)
    reports, e = validate_reports(raw, stores, menu)
    errors += e
    return TrialData(stores, menu, baseline, sellout, reports, errors)


def taipei_now() -> datetime:
    return datetime.now(TZ).replace(tzinfo=None, second=0, microsecond=0)


# ---------------------------------------------------------------------------
# 回報
# ---------------------------------------------------------------------------

def add_report(session_id: str, store_id: str, target: str, kind: str, value: str, at: datetime,
               people: float | None = None, photo: str = "", reports_file: str = "reports.csv",
               data_dir: Path = TRIAL_DIR) -> tuple[bool, str]:
    if kind not in REPORT_VALUES or value not in REPORT_VALUES[kind]:
        return False, "回報內容不正確"
    target = "" if kind == "crowd" else target
    path = data_dir / reports_file
    old = _read(path, REPORT_COLUMNS)
    for r in old.itertuples():
        if (r.session_id, r.store_id, r.target, r.kind) != (session_id, store_id, target, kind):
            continue
        try:
            prev = datetime.strptime(r.reported_at, TIME_FMT)
        except ValueError:
            continue
        if timedelta(0) <= at - prev < timedelta(minutes=REPORT_COOLDOWN):
            return False, f"你在 {REPORT_COOLDOWN} 分鐘內回報過這一項了，晚點再回報吧"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(REPORT_COLUMNS)
        w.writerow([at.strftime(TIME_FMT), session_id, store_id, target, kind, value,
                    "" if people is None else int(round(people)), photo])
    return True, "謝謝回報！其他同學現在就看得到"


def _active(reports: pd.DataFrame, kind: str, now: datetime) -> pd.DataFrame:
    """有效回報：0–30 分鐘內，每人每個項目只留最新一筆，加上時間衰減權重。"""
    df = reports[reports["kind"] == kind].copy()
    if df.empty:
        return df.assign(age=pd.Series(dtype=float), weight=pd.Series(dtype=float))
    df["age"] = (now - pd.to_datetime(df["reported_at"])).dt.total_seconds() / 60
    df = df[(df["age"] >= 0) & (df["age"] <= REPORT_MAX_AGE)]
    df = df.sort_values("reported_at", kind="stable").groupby(["store_id", "target", "session_id"]).tail(1)
    df["weight"] = 0.5 ** (df["age"] / REPORT_HALF_LIFE)
    return df


def crowd_from_reports(reports: pd.DataFrame, store_id: str, now: datetime) -> dict | None:
    df = _active(reports, "crowd", now)
    df = df[df["store_id"] == store_id]
    if df.empty:
        return None
    people = df["people"].where(df["people"].notna(), df["value"].map(CROWD_PEOPLE)).astype(float)
    avg = float((people * df["weight"]).sum() / df["weight"].sum())
    return {"people": avg, "count": len(df), "age": int(df["age"].min()), "photo_ai": bool(df["people"].notna().any())}


def level_status(reports: pd.DataFrame, kind: str, store_id: str, target: str, now: datetime,
                 severity: dict[str, int]) -> dict | None:
    """貨架或餐點的回報結論：權重最高者勝；同分取較嚴重的狀態，寧可提醒也不要讓人白跑。"""
    df = _active(reports, kind, now)
    df = df[(df["store_id"] == store_id) & (df["target"] == target)]
    if df.empty:
        return None
    w = df.groupby("value")["weight"].sum()
    status = max(w.index, key=lambda v: (round(w[v], 6), severity[v]))
    support = df[df["value"] == status]
    return {"status": status, "count": len(support), "age": int(support["age"].min())}


# ---------------------------------------------------------------------------
# 歷史推估
# ---------------------------------------------------------------------------

def _slot(now: datetime) -> str:
    return now.replace(minute=0 if now.minute < 30 else 30).strftime("%H:%M")


def baseline_level(baseline: pd.DataFrame, store_id: str, now: datetime) -> tuple[str, str] | None:
    """回傳 (人潮等級, 來源)。先找同星期的資料，沒有再用 all（每天通用）。"""
    b = baseline[(baseline["store_id"] == store_id) & (baseline["time_slot"] == _slot(now))]
    for wd in (str(now.weekday()), "all"):
        hit = b[b["weekday"] == wd]
        if not hit.empty:
            r = hit.iloc[0]
            return r["level"], r["source"]
    return None


SOURCE_TEXT = {"google": "Google 地圖熱門時段", "estimate": "經驗推估", "google+estimate": "Google 地圖熱門時段與經驗推估",
               "reports": "歷史回報統計"}


def usual_sellout(data: TrialData, all_reports: pd.DataFrame, store_id: str, target: str) -> tuple[time, str] | None:
    """「通常幾點賣完」：至少 2 天有人回報空了／賣完了，就用回報時間的中位數；否則用經驗推估。"""
    sold = all_reports[(all_reports["store_id"] == store_id) & (all_reports["target"] == target)
                       & all_reports["value"].isin(["empty", "sold_out"])]
    if not sold.empty:
        first = sold.groupby(sold["reported_at"].dt.date)["reported_at"].min()
        if len(first) >= 2:
            minutes = sorted(t.hour * 60 + t.minute for t in first)
            m = minutes[len(minutes) // 2]
            return time(m // 60, m % 60), "reports"
    hit = data.sellout[(data.sellout["store_id"] == store_id) & (data.sellout["target"] == target)]
    if hit.empty or not hit.iloc[0]["usual_time"]:
        return None
    return datetime.strptime(hit.iloc[0]["usual_time"], "%H:%M").time(), hit.iloc[0]["source"]


# ---------------------------------------------------------------------------
# 飲食限制
# ---------------------------------------------------------------------------

def parse_diet(text: str | None) -> set[str]:
    return {x for x in str(text or "").split(",") if x in DIET_OPTIONS}


def edible(item: pd.Series | dict, diet: set[str]) -> tuple[bool, str]:
    """依菜單標註判斷能不能吃。標註 opt＝可以自己選擇避開（例如自助餐配菜），算可以吃但加註。"""
    notes = []
    if "nopork" in diet and item["pork"] == "yes":
        return False, "含豬肉"
    if "nobeef" in diet and item["beef"] == "yes":
        return False, "含牛肉"
    if "vegan" in diet and item["veg"] not in ("vegan", "opt"):
        return False, "非全素"
    if "lacto" in diet and item["veg"] not in ("lacto", "vegan", "opt"):
        return False, "非素食"
    if "nospicy" in diet and item["spicy"] == "yes":
        return False, "會辣"
    if any(item[k] == "opt" for k in ("pork", "beef", "veg", "spicy")) and diet:
        notes.append("可自選避開")
    if item.get("inferred") == "1":
        notes.append("成分為推測")
    return True, "、".join(notes)


# ---------------------------------------------------------------------------
# 首頁總覽
# ---------------------------------------------------------------------------

def store_overview(data: TrialData, now: datetime, diet: set[str],
                   history: pd.DataFrame | None = None) -> pd.DataFrame:
    """每家店一列：營業狀態、預估等待、資料來源、貨架或熱門餐點狀態、可吃的餐點數。"""
    history = data.reports if history is None else history
    rows = []
    for _, s in data.stores.iterrows():
        status, status_text = open_status(s, now)
        service = SERVICE_MINUTES.get(s["store_type"], 1.0)
        crowd = crowd_from_reports(data.reports, s["store_id"], now)
        if crowd:
            people = crowd["people"]
            src = "photo" if crowd["photo_ai"] else "report"
            src_text = f"👥 {crowd['count']} 人回報・{crowd['age']} 分鐘前" + ("（含照片辨識）" if crowd["photo_ai"] else "")
        elif (b := baseline_level(data.baseline, s["store_id"], now)) is not None:
            people = CROWD_PEOPLE[b[0]]
            src = "baseline"
            src_text = f"📊 依{SOURCE_TEXT.get(b[1], b[1])}，實際情況請親自確認"
        else:
            people, src, src_text = None, "none", "尚無資料"

        items = data.menu[data.menu["store_id"] == s["store_id"]]
        ok = [edible(it, diet)[0] for _, it in items.iterrows()]
        alerts = []
        if s["store_type"] == "convenience":
            targets = [(k, "shelf", SHELF_SEVERITY) for k in SHELVES]
        else:
            targets = [(it["item_id"], "stock", STOCK_SEVERITY) for _, it in items[items["popular"] == "1"].iterrows()]
        states = {}
        for target, kind, sev in targets:
            st_ = level_status(data.reports, kind, s["store_id"], target, now, sev)
            usual = usual_sellout(data, history, s["store_id"], target)
            states[target] = {"report": st_, "usual": usual}
            if usual and status == "open":
                gap = (datetime.combine(now.date(), usual[0]) - now).total_seconds() / 60
                known = st_ and st_["status"] in ("plenty", "empty", "sold_out")
                if -60 <= gap <= NEAR_SELLOUT_MIN and not known:
                    name = SHELVES.get(target) or items.set_index("item_id")["item_name"].get(target, target)
                    alerts.append(f"{name}通常 {usual[0]:%H:%M} 左右{'就空了' if kind == 'shelf' else '賣完'}")
        if status != "open":
            people, src, src_text = None, "closed", status_text
        rows.append({
            "store_id": s["store_id"], "store_name": s["store_name"], "store_type": s["store_type"],
            "area": s["area"], "location": s["location"], "note": s["note"],
            "status": status, "status_text": status_text,
            "people": people, "wait_min": None if people is None else round(people * service, 1),
            "source": src, "source_text": src_text,
            "states": states, "sellout_alerts": alerts,
            "edible_count": int(sum(ok)), "item_count": len(items),
        })
    df = pd.DataFrame(rows)
    order = {"open": 0, "closed": 1, "closed_today": 2}
    df["_o"] = df["status"].map(order)
    df["_w"] = df["wait_min"].fillna(999)
    df["_d"] = (df["store_type"] != "convenience") & (df["item_count"] > 0) & (df["edible_count"] == 0)
    return df.sort_values(["_o", "_d", "_w", "store_id"]).drop(columns=["_o", "_w", "_d"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 照片：模糊人臉、30 分鐘後刪除
# ---------------------------------------------------------------------------

_face_detector = None


def _detector():
    """OpenCV 內建人臉偵測。用記憶體讀模型檔，避開 Windows 中文路徑讀檔失敗的問題。"""
    global _face_detector
    if _face_detector is None:
        import cv2
        xml = Path(cv2.data.haarcascades, "haarcascade_frontalface_default.xml").read_text(encoding="utf-8")
        fs = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        det = cv2.CascadeClassifier()
        if not det.read(fs.getFirstTopLevelNode()):
            raise RuntimeError("人臉偵測模型載入失敗")
        _face_detector = det
    return _face_detector


MAX_UPLOAD_MB = 10            # 和 .streamlit/config.toml 的 server.maxUploadSize 一致
MAX_PIXELS = 40_000_000       # 4000 萬像素；手機照片約 1200 萬
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG"}   # MPO：Samsung 等手機拍的 JPEG，副檔名一樣是 .jpg/.jpeg


def check_image(image_bytes: bytes) -> str | None:
    """處理照片前的安全檢查：只讀檔頭，不解碼整張圖。沒問題回傳 None，否則回傳給使用者看的原因。

    防止「解壓縮炸彈」：檔案很小，但解開後有好幾億像素，會把伺服器記憶體塞爆。
    """
    from io import BytesIO

    from PIL import Image
    if len(image_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        return f"照片太大，請小於 {MAX_UPLOAD_MB} MB"
    try:
        with Image.open(BytesIO(image_bytes)) as img:   # 只讀檔頭
            fmt, (w, h) = img.format, img.size
    except Exception:  # noqa: BLE001 — 讀不出來（壞檔、偽裝成圖片的檔案、超大炸彈）一律拒絕
        return "無法讀取這張照片，請換一張 JPG 或 PNG"
    if fmt not in ALLOWED_FORMATS:
        return "只接受 JPG 或 PNG 照片"
    if w * h > MAX_PIXELS:
        return "照片解析度太高，請用手機一般拍照模式重拍"
    return None


def blur_faces(image_bytes: bytes, max_side: int = 1280) -> tuple[bytes, int]:
    """回傳 (模糊後的 JPEG, 偵測到的人臉數)。重新編碼也會去掉 EXIF（含 GPS）。失敗時拋出例外。"""
    import cv2
    import numpy as np
    if (problem := check_image(image_bytes)) is not None:
        raise ValueError(problem)
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("無法讀取照片")
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _detector().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))
    for (x, y, fw, fh) in faces:
        pad = int(0.25 * max(fw, fh))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(img.shape[1], x + fw + pad), min(img.shape[0], y + fh + pad)
        k = max(31, (max(x1 - x0, y1 - y0) // 2) | 1)
        img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (k, k), 0)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("照片編碼失敗")
    return buf.tobytes(), len(faces)


def prepare_photo(image_bytes: bytes) -> tuple[bytes | None, int, str | None]:
    """送給 AI 之前的唯一入口：回傳 (模糊人臉後的 JPEG, 人臉數, 問題說明)。

    任何一步失敗都回傳 (None, 0, 原因)，原圖絕對不會送出去：
    原圖可能有清楚的人臉和 GPS 定位，送到第三方（OpenRouter）就違反我們的隱私承諾。
    """
    if (problem := check_image(image_bytes)) is not None:
        return None, 0, problem
    try:
        jpeg, faces = blur_faces(image_bytes)
    except Exception:  # noqa: BLE001
        return None, 0, "照片處理失敗（無法模糊人臉），為了保護隱私不會送出。請改用上面的按鈕回報"
    return jpeg, faces, None


def save_photo(jpeg: bytes, photo_dir: Path = PHOTO_DIR) -> str:
    photo_dir.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex}.jpg"
    (photo_dir / name).write_bytes(jpeg)
    return name


def purge_photos(now_ts: float, photo_dir: Path = PHOTO_DIR, max_age_min: int = PHOTO_MAX_AGE) -> int:
    """刪掉存放超過 30 分鐘的照片（依檔案時間，與示範時間無關）。"""
    if not photo_dir.exists():
        return 0
    n = 0
    for p in photo_dir.glob("*.jpg"):
        if now_ts - p.stat().st_mtime > max_age_min * 60:
            p.unlink(missing_ok=True)
            n += 1
    return n


# ---------------------------------------------------------------------------
# 照片辨識用量限制
# ---------------------------------------------------------------------------

DAILY_PHOTO_LIMIT = 100
SESSION_PHOTO_COOLDOWN = 5  # 分鐘


def use_quota(today: date, usage_file: Path = TRIAL_DIR / "vision_usage.json",
              limit: int = DAILY_PHOTO_LIMIT) -> bool:
    """全站每天最多辨識 limit 張；還有額度就記一次並回傳 True。"""
    data = {}
    if usage_file.exists():
        try:
            data = json.loads(usage_file.read_text(encoding="utf-8"))
        except ValueError:
            data = {}
    key = today.isoformat()
    if data.get("date") != key:
        data = {"date": key, "count": 0}
    if data["count"] >= limit:
        return False
    data["count"] += 1
    usage_file.parent.mkdir(parents=True, exist_ok=True)
    usage_file.write_text(json.dumps(data), encoding="utf-8")
    return True


# ---------------------------------------------------------------------------
# 示範回報（讓 12/14 晚上報告時，也能展示「中午 12:10」的畫面）
# ---------------------------------------------------------------------------

DEMO_NOW = datetime(2026, 12, 14, 12, 10)  # 週一


def write_demo_reports(data_dir: Path = TRIAL_DIR) -> None:
    d = DEMO_NOW.strftime("%Y-%m-%d")
    rows = [
        # 白鬍子：兩人回報排很長
        (f"{d} 12:02", "demo01", "T09", "", "crowd", "long", "", ""),
        (f"{d} 12:06", "demo02", "T09", "", "crowd", "long", "", ""),
        # 竹香：照片辨識 7 人
        (f"{d} 12:05", "demo03", "T10", "", "crowd", "medium", "7", ""),
        # 大嗑：不用排，但烤里肌快沒了
        (f"{d} 12:04", "demo04", "T08", "", "crowd", "none", "", ""),
        (f"{d} 12:04", "demo04", "T08", "D05", "stock", "low", "", ""),
        # 學央 7-11：便當空了（2 人）、飯糰剩幾個
        (f"{d} 12:01", "demo05", "T01", "", "crowd", "short", "", ""),
        (f"{d} 12:03", "demo05", "T01", "bento", "shelf", "empty", "", ""),
        (f"{d} 12:07", "demo06", "T01", "bento", "shelf", "empty", "", ""),
        (f"{d} 12:07", "demo06", "T01", "onigiri", "shelf", "few", "", ""),
        # 全家：便當還很多
        (f"{d} 12:08", "demo07", "T06", "", "crowd", "none", "", ""),
        (f"{d} 12:08", "demo07", "T06", "bento", "shelf", "plenty", "", ""),
        (f"{d} 12:08", "demo07", "T06", "salad", "shelf", "few", "", ""),
        # 之前幾天的「賣完」回報：讓「通常幾點賣完」有歷史統計可算
        ("2026-12-07 12:15", "demo08", "T01", "bento", "shelf", "empty", "", ""),
        ("2026-12-08 12:25", "demo08", "T01", "bento", "shelf", "empty", "", ""),
        ("2026-12-09 12:20", "demo09", "T01", "bento", "shelf", "empty", "", ""),
    ]
    with (data_dir / "demo_reports.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(REPORT_COLUMNS)
        w.writerows(rows)


if __name__ == "__main__":
    write_demo_reports()
    print("已重新產生 data/trial/demo_reports.csv")
