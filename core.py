"""MealRadar AI 核心邏輯：資料讀取與驗證、售完時間預測、推薦評分、自然語言條件解析。"""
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

WEIGHTS = {"availability": 0.35, "price": 0.25, "distance": 0.25, "freshness": 0.15}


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


@dataclass
class Dataset:
    stores: pd.DataFrame
    menu: pd.DataFrame
    inventory: pd.DataFrame
    sales: pd.DataFrame
    errors: list[str] = field(default_factory=list)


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

    return Dataset(stores, menu, inventory, sales, errors)


def append_inventory(rows: list[dict], data_dir: Path = DATA_DIR) -> None:
    """把店員確認過的庫存寫入 inventory_log.csv。rows 需含 item_id、quantity、updated_at、source、discount_price。"""
    path = data_dir / "inventory_log.csv"
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for r in rows:
            disc = r.get("discount_price")
            writer.writerow([r["item_id"], int(r["quantity"]), r["updated_at"].strftime(TIME_FMT), r["source"],
                             "" if disc is None or pd.isna(disc) else int(disc)])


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
    """每個品項取「今天、now 之前」最新一筆庫存紀錄，並計算預計售完時間。"""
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
    df["eta"] = [predictor.predict_sellout(r.item_id, r.quantity, now, weather, r.close_at)
                 for r in df.itertuples()]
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
        reason = None
        if r.quantity <= 0:
            reason = "已售完"
        elif r.walk_minutes > query.max_walk:
            reason = f"步行 {r.walk_minutes} 分鐘，超過上限"
        elif query.category and r.category != query.category:
            reason = "類型不符"
        elif r.effective_price > query.budget:
            reason = f"{r.effective_price} 元，超出預算"
        elif not (r.open_at <= arrival < r.close_at):
            reason = "抵達時未營業"
        elif pd.notna(r.eta) and r.eta <= arrival:
            reason = "預計抵達前售完"

        row = r._asdict()
        row["arrival"] = arrival
        if reason:
            row["reason"] = reason
            excluded.append(row)
            continue

        if pd.isna(r.eta):
            avail = 100.0
        else:
            avail = _clamp((r.eta - arrival).total_seconds() / 60 / 60 * 100)
        price = 60 + 40 * (query.budget - r.effective_price) / max(query.budget, 1)
        if pd.notna(r.discount_price):
            price += 15
        price = _clamp(price)
        dist = _clamp(100 - 70 * r.walk_minutes / max(query.max_walk, 1))
        fresh = _clamp(100 - r.age_min * 100 / 60)
        row.update({
            "fit_availability": round(avail, 1), "fit_price": round(price, 1),
            "fit_distance": round(dist, 1), "fit_freshness": round(fresh, 1),
            "score": round(WEIGHTS["availability"] * avail + WEIGHTS["price"] * price
                           + WEIGHTS["distance"] * dist + WEIGHTS["freshness"] * fresh, 1),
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
