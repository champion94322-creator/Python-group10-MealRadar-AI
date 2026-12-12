"""MealRadar AI 核心邏輯：資料讀取與驗證、顧客回報、售完時間預測、推薦評分、自然語言條件解析。"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

STORE_TYPES = {"convenience", "food_truck", "buffet", "snack"}
CATEGORIES = {"rice", "noodle", "bread", "drink", "light"}
WEATHERS = {"sunny", "rainy", "cold"}
SOURCES = {"photo_ai", "manual"}

CATEGORY_LABELS = {"rice": "飯類", "noodle": "麵類", "bread": "麵包", "drink": "飲料", "light": "輕食"}
WEATHER_LABELS = {"sunny": "晴天", "rainy": "雨天", "cold": "寒流"}
STORE_TYPE_LABELS = {"convenience": "便利商店", "food_truck": "餐車", "buffet": "自助餐", "snack": "小吃店"}

SLOT = timedelta(minutes=10)
STALE_MINUTES = 30
TIME_FMT = "%Y-%m-%d %H:%M"

WEIGHTS = {"availability": 0.30, "price": 0.20, "distance": 0.20, "wait": 0.15, "freshness": 0.15}

# 顧客回報
STOCK_LABELS = {"plenty": "還很多", "low": "快沒了", "sold_out": "賣完了"}
CROWD_LABELS = {"none": "不用排", "short": "排 1–5 人", "medium": "排 6–10 人", "long": "超過 10 人"}
REPORT_VALUES = {"stock": set(STOCK_LABELS), "crowd": set(CROWD_LABELS)}
STOCK_SEVERITY = {"plenty": 0, "low": 1, "sold_out": 2}
CROWD_PEOPLE = {"none": 0, "short": 3, "medium": 8, "long": 12}            # 各級距的代表排隊人數
SERVICE_MINUTES = {"convenience": 0.5, "food_truck": 1.5, "buffet": 1.0, "snack": 1.2}  # 每位客人結帳分鐘數
REPORT_HALF_LIFE = 15      # 回報每過 15 分鐘權重減半
REPORT_MAX_AGE = 30        # 超過 30 分鐘的回報不再採用
REPORT_COOLDOWN = 5        # 同一人對同一項目 5 分鐘內只能回報一次
CONFIRM_REPORTERS = 2      # 至少 2 人回報「賣完了」才從推薦清單排除
LOW_STOCK_MINUTES = 15     # 回報「快沒了」時，視為 15 分鐘內可能售完
WAIT_UNKNOWN_FIT = 80      # 沒有人潮回報時的等待分數（中性偏高）
REPORT_COLUMNS = ["reported_at", "session_id", "store_id", "item_id", "kind", "value"]


# ---------------------------------------------------------------------------
# 資料讀取與驗證
# ---------------------------------------------------------------------------

def _nonneg_int(value: str, name: str) -> int:
    try:
        n = int(str(value).strip())
    except ValueError:
        raise ValueError(f"{name} 不是整數：{value!r}") from None
    if n < 0:
        raise ValueError(f"{name} 不得為負數：{n}")
    return n


def _parse_hhmm(value: str, name: str) -> time:
    try:
        return datetime.strptime(str(value).strip(), "%H:%M").time()
    except ValueError:
        raise ValueError(f"{name} 時間格式錯誤（應為 HH:MM）：{value!r}") from None


def validate_stores(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rows, errors, seen = [], [], set()
    for i, r in df.iterrows():
        try:
            sid = str(r["store_id"]).strip()
            if not sid:
                raise ValueError("store_id 空白")
            if sid in seen:
                raise ValueError(f"store_id 重複：{sid}")
            if r["store_type"] not in STORE_TYPES:
                raise ValueError(f"未知的 store_type：{r['store_type']!r}")
            rows.append({
                "store_id": sid,
                "store_name": str(r["store_name"]).strip(),
                "store_type": r["store_type"],
                "location": str(r["location"]).strip(),
                "walk_minutes": _nonneg_int(r["walk_minutes"], "walk_minutes"),
                "open_time": _parse_hhmm(r["open_time"], "open_time"),
                "close_time": _parse_hhmm(r["close_time"], "close_time"),
            })
            seen.add(sid)
        except ValueError as e:
            errors.append(f"stores.csv 第 {i + 2} 列：{e}")
    cols = ["store_id", "store_name", "store_type", "location", "walk_minutes", "open_time", "close_time"]
    return pd.DataFrame(rows, columns=cols), errors


def validate_menu(df: pd.DataFrame, store_ids: set[str]) -> tuple[pd.DataFrame, list[str]]:
    rows, errors, seen = [], [], set()
    for i, r in df.iterrows():
        try:
            iid = str(r["item_id"]).strip()
            if not iid:
                raise ValueError("item_id 空白")
            if iid in seen:
                raise ValueError(f"item_id 重複：{iid}")
            if r["store_id"] not in store_ids:
                raise ValueError(f"對應不到店家：{r['store_id']!r}")
            if r["category"] not in CATEGORIES:
                raise ValueError(f"未知的 category：{r['category']!r}")
            price = _nonneg_int(r["price"], "price")
            if price == 0:
                raise ValueError("price 必須大於 0")
            rows.append({"item_id": iid, "store_id": r["store_id"], "item_name": str(r["item_name"]).strip(),
                         "category": r["category"], "price": price})
            seen.add(iid)
        except ValueError as e:
            errors.append(f"menu_items.csv 第 {i + 2} 列：{e}")
    return pd.DataFrame(rows, columns=["item_id", "store_id", "item_name", "category", "price"]), errors


def validate_inventory(df: pd.DataFrame, item_ids: set[str]) -> tuple[pd.DataFrame, list[str]]:
    rows, errors = [], []
    for i, r in df.iterrows():
        try:
            if r["item_id"] not in item_ids:
                raise ValueError(f"對應不到餐點：{r['item_id']!r}")
            if r["source"] not in SOURCES:
                raise ValueError(f"未知的 source：{r['source']!r}")
            try:
                updated = datetime.strptime(str(r["updated_at"]).strip(), TIME_FMT)
            except ValueError:
                raise ValueError(f"updated_at 格式錯誤：{r['updated_at']!r}") from None
            disc_raw = str(r["discount_price"]).strip()
            discount = _nonneg_int(disc_raw, "discount_price") if disc_raw else None
            rows.append({"item_id": r["item_id"], "quantity": _nonneg_int(r["quantity"], "quantity"),
                         "updated_at": updated, "source": r["source"], "discount_price": discount})
        except ValueError as e:
            errors.append(f"inventory_log.csv 第 {i + 2} 列：{e}")
    return pd.DataFrame(rows, columns=["item_id", "quantity", "updated_at", "source", "discount_price"]), errors


def validate_sales(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    out["weekday"] = pd.to_numeric(out["weekday"], errors="coerce")
    out["sold"] = pd.to_numeric(out["sold"], errors="coerce")
    bad = (out["weekday"].isna() | ~out["weekday"].between(0, 6) | out["sold"].isna() | (out["sold"] < 0)
           | ~out["weather"].isin(WEATHERS))
    errors = [f"sales_history.csv 有 {int(bad.sum())} 列格式錯誤，已略過"] if bad.any() else []
    out = out[~bad].copy()
    out["weekday"] = out["weekday"].astype(int)
    out["sold"] = out["sold"].astype(int)
    return out, errors


def validate_reports(df: pd.DataFrame, menu: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """顧客回報：stock 要對應到該店的餐點；crowd 只看店家，item_id 留空。"""
    item_store = dict(zip(menu["item_id"], menu["store_id"]))
    store_ids = set(menu["store_id"])
    rows, errors = [], []
    for i, r in df.iterrows():
        try:
            try:
                at = datetime.strptime(str(r["reported_at"]).strip(), TIME_FMT)
            except ValueError:
                raise ValueError(f"reported_at 格式錯誤：{r['reported_at']!r}") from None
            sid = str(r["session_id"]).strip()
            if not sid:
                raise ValueError("session_id 空白")
            kind, value = str(r["kind"]).strip(), str(r["value"]).strip()
            if kind not in REPORT_VALUES:
                raise ValueError(f"未知的 kind：{kind!r}")
            if value not in REPORT_VALUES[kind]:
                raise ValueError(f"{kind} 不接受的 value：{value!r}")
            store_id, item_id = str(r["store_id"]).strip(), str(r["item_id"]).strip()
            if store_id not in store_ids:
                raise ValueError(f"對應不到店家：{store_id!r}")
            if kind == "stock" and item_store.get(item_id) != store_id:
                raise ValueError(f"餐點 {item_id!r} 不屬於店家 {store_id}")
            rows.append({"reported_at": at, "session_id": sid, "store_id": store_id,
                         "item_id": item_id if kind == "stock" else "", "kind": kind, "value": value})
        except ValueError as e:
            errors.append(f"customer_reports.csv 第 {i + 2} 列：{e}")
    return pd.DataFrame(rows, columns=REPORT_COLUMNS), errors


def _empty_reports() -> pd.DataFrame:
    return pd.DataFrame(columns=REPORT_COLUMNS)


@dataclass
class Dataset:
    stores: pd.DataFrame
    menu: pd.DataFrame
    inventory: pd.DataFrame
    sales: pd.DataFrame
    errors: list[str] = field(default_factory=list)
    reports: pd.DataFrame = field(default_factory=_empty_reports)


def _read_csv(path: Path, required: list[str]) -> tuple[pd.DataFrame, list[str]]:
    empty = pd.DataFrame(columns=required)
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        return empty, [f"找不到資料檔：{path.name}（請先執行 python generate_data.py）"]
    except Exception as e:  # noqa: BLE001 — 任何讀檔錯誤都轉成提示，不讓程式中斷
        return empty, [f"無法讀取 {path.name}：{e}"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return empty, [f"{path.name} 缺少欄位：{', '.join(missing)}"]
    return df, []


def load_all(data_dir: Path = DATA_DIR) -> Dataset:
    errors: list[str] = []

    raw, e = _read_csv(data_dir / "stores.csv",
                       ["store_id", "store_name", "store_type", "location", "walk_minutes", "open_time", "close_time"])
    errors += e
    stores, e = validate_stores(raw)
    errors += e

    raw, e = _read_csv(data_dir / "menu_items.csv", ["item_id", "store_id", "item_name", "category", "price"])
    errors += e
    menu, e = validate_menu(raw, set(stores["store_id"]))
    errors += e

    raw, e = _read_csv(data_dir / "inventory_log.csv",
                       ["item_id", "quantity", "updated_at", "source", "discount_price"])
    errors += e
    inventory, e = validate_inventory(raw, set(menu["item_id"]))
    errors += e

    raw, e = _read_csv(data_dir / "sales_history.csv",
                       ["date", "weekday", "time_slot", "item_id", "weather", "is_break_peak", "sold"])
    errors += e
    sales, e = validate_sales(raw)
    errors += e

    reports = _empty_reports()
    if (data_dir / "customer_reports.csv").exists():  # 回報檔可有可無，沒有就當作還沒人回報
        raw, e = _read_csv(data_dir / "customer_reports.csv", REPORT_COLUMNS)
        errors += e
        reports, e = validate_reports(raw, menu)
        errors += e

    return Dataset(stores, menu, inventory, sales, errors, reports)


def append_inventory(rows: list[dict], data_dir: Path = DATA_DIR) -> None:
    """把店員確認過的庫存寫入 inventory_log.csv。rows 需含 item_id、quantity、updated_at、source、discount_price。"""
    path = data_dir / "inventory_log.csv"
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for r in rows:
            disc = r.get("discount_price")
            writer.writerow([r["item_id"], int(r["quantity"]), r["updated_at"].strftime(TIME_FMT), r["source"],
                             "" if disc is None or pd.isna(disc) else int(disc)])


def add_report(session_id: str, store_id: str, item_id: str, kind: str, value: str, at: datetime,
               data_dir: Path = DATA_DIR) -> tuple[bool, str]:
    """寫入一筆顧客回報。同一人對同一項目 REPORT_COOLDOWN 分鐘內重複回報會被擋下。"""
    if kind not in REPORT_VALUES or value not in REPORT_VALUES[kind]:
        return False, "回報內容不正確"
    target = item_id if kind == "stock" else store_id
    path = data_dir / "customer_reports.csv"
    if path.exists():
        raw, _ = _read_csv(path, REPORT_COLUMNS)
        for r in raw.itertuples():
            if r.session_id != session_id or r.kind != kind:
                continue
            if (r.item_id if kind == "stock" else r.store_id) != target:
                continue
            try:
                prev = datetime.strptime(r.reported_at, TIME_FMT)
            except ValueError:
                continue
            if timedelta(0) <= at - prev < timedelta(minutes=REPORT_COOLDOWN):
                return False, f"你在 {REPORT_COOLDOWN} 分鐘內回報過這一項了，晚點再回報吧"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(REPORT_COLUMNS)
        w.writerow([at.strftime(TIME_FMT), session_id, store_id, item_id if kind == "stock" else "", kind, value])
    return True, "謝謝回報！其他同學現在就看得到"


def _active_reports(reports: pd.DataFrame, kind: str, now: datetime) -> pd.DataFrame:
    """取出仍有效的回報（0–REPORT_MAX_AGE 分鐘內），每人每個項目只留最新一筆，並計算時間衰減權重。"""
    df = reports[reports["kind"] == kind].copy()
    if df.empty:
        return df.assign(age_min=pd.Series(dtype=float), weight=pd.Series(dtype=float))
    df["age_min"] = (now - pd.to_datetime(df["reported_at"])).dt.total_seconds() / 60
    df = df[(df["age_min"] >= 0) & (df["age_min"] <= REPORT_MAX_AGE)]
    target = "item_id" if kind == "stock" else "store_id"
    df = df.sort_values("reported_at", kind="stable").groupby([target, "session_id"]).tail(1)
    df["weight"] = 0.5 ** (df["age_min"] / REPORT_HALF_LIFE)
    return df


def summarize_stock_reports(reports: pd.DataFrame, now: datetime,
                            store_updated: dict[str, datetime]) -> pd.DataFrame:
    """每個品項的顧客回報結論。店家在回報之後重新更新過，該回報就不再採用（店家資料優先）。

    回傳欄位：item_id、report_status、report_count（支持該結論的人數）、report_age（最新一筆幾分鐘前）。
    """
    cols = ["item_id", "report_status", "report_count", "report_age"]
    df = _active_reports(reports, "stock", now)
    if df.empty:
        return pd.DataFrame(columns=cols)
    store_time = df["item_id"].map(store_updated)
    df = df[store_time.isna() | (pd.to_datetime(df["reported_at"]) > store_time)]
    rows = []
    for item_id, g in df.groupby("item_id"):
        w = g.groupby("value")["weight"].sum()
        # 權重最高者為結論；同分時取較嚴重的狀態，寧可提醒也不要讓人白跑
        status = max(w.index, key=lambda v: (round(w[v], 6), STOCK_SEVERITY[v]))
        support = g[g["value"] == status]
        rows.append({"item_id": item_id, "report_status": status, "report_count": len(support),
                     "report_age": int(support["age_min"].min())})
    return pd.DataFrame(rows, columns=cols)


def summarize_crowd_reports(reports: pd.DataFrame, stores: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """每家店的人潮：依時間衰減權重平均排隊人數，再乘上該類店家每位客人的結帳時間得到等待分鐘數。"""
    cols = ["store_id", "queue_people", "wait_min", "crowd_count", "crowd_age"]
    df = _active_reports(reports, "crowd", now)
    if df.empty:
        return pd.DataFrame(columns=cols)
    service = dict(zip(stores["store_id"], stores["store_type"].map(SERVICE_MINUTES)))
    rows = []
    for store_id, g in df.groupby("store_id"):
        people = float((g["value"].map(CROWD_PEOPLE) * g["weight"]).sum() / g["weight"].sum())
        rows.append({"store_id": store_id, "queue_people": round(people, 1),
                     "wait_min": round(people * service.get(store_id, 1.0), 1),
                     "crowd_count": len(g), "crowd_age": int(g["age_min"].min())})
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# 售完時間預測（MVP：歷史平均法）
# ---------------------------------------------------------------------------

def floor_slot(t: datetime) -> datetime:
    return t.replace(minute=t.minute - t.minute % 10, second=0, microsecond=0)


class SellOutPredictor:
    """以歷史「同品項、同星期、同時段、同天氣」的平均銷量估算每 10 分鐘銷售速度。

    資料不足時依序放寬條件：去掉星期 → 去掉天氣 → 只看時段。
    """

    LEVELS = [
        ["item_id", "weekday", "time_slot", "weather"],
        ["item_id", "time_slot", "weather"],
        ["item_id", "weekday", "time_slot"],
        ["item_id", "time_slot"],
    ]

    def __init__(self, sales: pd.DataFrame):
        self.tables = [(keys, sales.groupby(keys)["sold"].mean().to_dict()) if len(sales) else (keys, {})
                       for keys in self.LEVELS]

    def rate(self, item_id: str, when: datetime, weather: str) -> float:
        ctx = {"item_id": item_id, "weekday": when.weekday(), "time_slot": when.strftime("%H:%M"),
               "weather": weather}
        for keys, table in self.tables:
            key = tuple(ctx[k] for k in keys)
            if key in table:
                return float(table[key])
        return 0.0

    def predict_sellout(self, item_id: str, quantity: int, now: datetime, weather: str,
                        close_at: datetime) -> datetime | None:
        """回傳預計售完時間；打烊前賣不完則回傳 None。"""
        if quantity <= 0:
            return now
        remaining = float(quantity)
        t = floor_slot(now)
        while t < close_at:
            start = max(t, now)
            end = min(t + SLOT, close_at)
            r = self.rate(item_id, t, weather)
            sold = r * ((end - start) / SLOT)
            if r > 0 and sold >= remaining:
                return start + SLOT * (remaining / r)
            remaining -= sold
            t += SLOT
        return None


# ---------------------------------------------------------------------------
# 目前餘量列表
# ---------------------------------------------------------------------------

def current_listing(ds: Dataset, predictor: SellOutPredictor, now: datetime, weather: str) -> pd.DataFrame:
    """每個品項取「今天、now 之前」最新一筆庫存紀錄，計算預計售完時間，再合併顧客回報。

    顧客回報的影響：
    - 「快沒了」或只有 1 人回報「賣完了」：售完預測提前到最晚 now + LOW_STOCK_MINUTES。
    - 至少 CONFIRM_REPORTERS 人回報「賣完了」：customer_sold_out = True，推薦時排除。
    - 顧客回報也算資料新鮮度：店家資料過時、但有顧客剛回報，就不再標示「資料可能不準」。
    """
    inv = ds.inventory
    inv = inv[(inv["updated_at"] <= now) & (inv["updated_at"].dt.date == now.date())]
    latest = inv.sort_values("updated_at", kind="stable").groupby("item_id").tail(1)
    df = latest.merge(ds.menu, on="item_id").merge(ds.stores, on="store_id")
    if df.empty:
        return df

    df["discount_price"] = df["discount_price"].astype("Int64")
    df["effective_price"] = df["discount_price"].fillna(df["price"]).astype(int)
    df["age_min"] = ((now - df["updated_at"]).dt.total_seconds() // 60).astype(int)
    df["stale"] = df["age_min"] > STALE_MINUTES
    df["open_at"] = df["open_time"].map(lambda t: datetime.combine(now.date(), t))
    df["close_at"] = df["close_time"].map(lambda t: datetime.combine(now.date(), t))
    df["eta_model"] = [predictor.predict_sellout(r.item_id, r.quantity, now, weather, r.close_at)
                       for r in df.itertuples()]

    stock = summarize_stock_reports(ds.reports, now, dict(zip(df["item_id"], df["updated_at"])))
    df = df.merge(stock, on="item_id", how="left")
    crowd = summarize_crowd_reports(ds.reports, ds.stores, now)
    df = df.merge(crowd, on="store_id", how="left")

    for c in ["report_age", "queue_people", "wait_min", "crowd_count"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["report_status"] = df["report_status"].astype(object).where(df["report_status"].notna(), None)
    df["report_count"] = df["report_count"].fillna(0).astype(int)
    df["customer_sold_out"] = (df["report_status"] == "sold_out") & (df["report_count"] >= CONFIRM_REPORTERS)
    warn = df["report_status"].isin(["low", "sold_out"])
    cap = now + timedelta(minutes=LOW_STOCK_MINUTES)
    df["eta"] = [min(e, cap) if w and pd.notna(e) else (cap if w else e)
                 for e, w in zip(df["eta_model"], warn)]
    df["eta"] = df["eta"].astype(object).where(df["eta"].notna(), None)

    df["fresh_age"] = df[["age_min", "report_age"]].min(axis=1).astype(int)
    df["stale"] = df["fresh_age"] > STALE_MINUTES
    return df.sort_values("item_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 推薦評分
# ---------------------------------------------------------------------------

@dataclass
class Query:
    budget: int = 100
    category: str | None = None   # None 代表不限
    max_walk: int = 10


def _clamp(x: float) -> float:
    return max(0.0, min(100.0, x))


def recommend(listing: pd.DataFrame, query: Query, now: datetime) -> tuple[pd.DataFrame, pd.DataFrame]:
    """回傳 (推薦清單, 被排除清單)。推薦清單依 score 由高到低排序。"""
    kept, excluded = [], []
    for r in listing.itertuples():
        arrival = now + timedelta(minutes=int(r.walk_minutes))
        wait = 0.0 if pd.isna(r.wait_min) else float(r.wait_min)
        pickup = arrival + timedelta(minutes=wait)  # 真正拿到餐點的時間＝走過去＋排隊
        reason = None
        if r.quantity <= 0:
            reason = "已售完"
        elif r.customer_sold_out:
            reason = f"顧客回報已售完（{r.report_count} 人）"
        elif r.walk_minutes > query.max_walk:
            reason = f"步行 {r.walk_minutes} 分鐘，超過上限"
        elif query.category and r.category != query.category:
            reason = "類型不符"
        elif r.effective_price > query.budget:
            reason = f"{r.effective_price} 元，超出預算"
        elif not (r.open_at <= arrival < r.close_at):
            reason = "抵達時未營業"
        elif pd.notna(r.eta) and r.eta <= pickup:
            reason = "預計抵達前售完"

        row = r._asdict()
        row["arrival"] = arrival
        row["pickup"] = pickup
        if reason:
            row["reason"] = reason
            excluded.append(row)
            continue

        if pd.isna(r.eta):
            avail = 100.0
        else:
            avail = _clamp((r.eta - pickup).total_seconds() / 60 / 60 * 100)
        price = 60 + 40 * (query.budget - r.effective_price) / max(query.budget, 1)
        if pd.notna(r.discount_price):
            price += 15
        price = _clamp(price)
        dist = _clamp(100 - 70 * r.walk_minutes / max(query.max_walk, 1))
        wait_fit = WAIT_UNKNOWN_FIT if pd.isna(r.wait_min) else _clamp(100 - wait * 100 / 15)
        fresh = _clamp(100 - r.fresh_age * 100 / 60)
        row.update({
            "fit_availability": round(avail, 1), "fit_price": round(price, 1),
            "fit_distance": round(dist, 1), "fit_wait": round(wait_fit, 1), "fit_freshness": round(fresh, 1),
            "score": round(WEIGHTS["availability"] * avail + WEIGHTS["price"] * price
                           + WEIGHTS["distance"] * dist + WEIGHTS["wait"] * wait_fit
                           + WEIGHTS["freshness"] * fresh, 1),
        })
        kept.append(row)

    ranked = pd.DataFrame(kept)
    if not ranked.empty:
        ranked = ranked.sort_values(["score", "item_id"], ascending=[False, True]).reset_index(drop=True)
    return ranked, pd.DataFrame(excluded)


# ---------------------------------------------------------------------------
# 自然語言條件解析（關鍵字規則版）
# ---------------------------------------------------------------------------

# 順序有意義：「麵包」要先於「麵」判斷
CATEGORY_KEYWORDS = [
    ("bread", ["麵包", "三明治", "吐司", "貝果", "bread"]),
    ("noodle", ["麵", "米粉", "冬粉", "noodle"]),
    ("rice", ["飯", "便當", "丼", "餐盒", "rice"]),
    ("drink", ["飲料", "咖啡", "茶", "drink"]),
    ("light", ["輕食", "沙拉", "清淡", "水果", "light"]),
]
NEAR_KEYWORDS = ["不想走太遠", "不要太遠", "近一點", "附近", "很近"]


def parse_query(text: str, default: Query | None = None) -> Query:
    """把一句話轉成查詢條件，例如「80 元內想吃飯，不想走太遠」→ Query(80, 'rice', 5)。"""
    q = Query(**vars(default or Query()))
    text = text.strip()

    m = re.search(r"(\d+)\s*(?:元|塊|块)", text) or re.search(r"\$\s*(\d+)", text)
    if m:
        q.budget = int(m.group(1))
    elif "便宜" in text:
        q.budget = 70

    m = re.search(r"(\d+)\s*分(?:鐘|钟)?", text)
    if m:
        q.max_walk = int(m.group(1))
    elif any(k in text for k in NEAR_KEYWORDS):
        q.max_walk = 5

    for cat, words in CATEGORY_KEYWORDS:
        if any(w in text for w in words):
            q.category = cat
            break
    return q
