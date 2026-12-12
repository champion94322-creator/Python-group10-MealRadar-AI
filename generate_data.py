"""產生 MealRadar AI 的示範資料（全部為虛構店家／模擬數據）。

執行：python generate_data.py
會覆寫 data/ 底下的五個 CSV（含模擬顧客回報），可用來把示範資料重設回初始狀態。
"""
from __future__ import annotations

import csv
import random
from datetime import date, datetime, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DEMO_DATE = date(2026, 12, 7)  # 示範日：星期一
HISTORY_DAYS = 56              # 示範日前 8 週的模擬銷售紀錄
SEED = 20261201

# store_id, store_name, store_type, location, walk_minutes, open_time, close_time
STORES = [
    ("S001", "小樹餐車", "food_truck", "工程一館旁", 3, "11:00", "14:00"),
    ("S002", "晨光便利商店", "convenience", "宿舍區一樓", 6, "07:00", "23:00"),
    ("S003", "好食自助餐", "buffet", "學生餐廳一樓", 4, "11:00", "20:00"),
    ("S004", "阿明小吃", "snack", "後門商圈", 9, "11:00", "20:30"),
    ("S005", "夜行餐車", "food_truck", "圖書館前廣場", 2, "17:00", "21:00"),
    ("S006", "綠葉輕食", "snack", "文學院旁", 5, "10:30", "20:00"),
]

# item_id, store_id, item_name, category, price, 平時每 10 分鐘平均銷量
MENU = [
    ("M001", "S001", "排骨便當", "rice", 80, 1.6),
    ("M002", "S001", "雞腿便當", "rice", 95, 1.3),
    ("M003", "S001", "古早味炒麵", "noodle", 70, 0.9),
    ("M004", "S002", "鮭魚飯糰", "rice", 39, 1.2),
    ("M005", "S002", "雞肉三明治", "bread", 49, 0.9),
    ("M006", "S002", "微波咖哩飯", "rice", 79, 0.8),
    ("M007", "S002", "無糖綠茶", "drink", 25, 1.0),
    ("M008", "S003", "三菜一肉餐盒", "rice", 75, 2.0),
    ("M009", "S003", "素食餐盒", "rice", 65, 0.7),
    ("M010", "S003", "滷肉飯套餐", "rice", 60, 1.4),
    ("M011", "S004", "牛肉麵", "noodle", 120, 0.9),
    ("M012", "S004", "餛飩麵", "noodle", 70, 1.0),
    ("M013", "S004", "雞肉飯", "rice", 50, 1.2),
    ("M014", "S005", "炸雞丼飯", "rice", 90, 1.5),
    ("M015", "S005", "烏龍麵", "noodle", 80, 0.9),
    ("M016", "S006", "雞胸沙拉", "light", 110, 0.7),
    ("M017", "S006", "全麥貝果", "bread", 55, 0.6),
    ("M018", "S006", "季節水果杯", "light", 60, 0.5),
]

# 示範日的庫存快照：(item_id, 時間, 數量, 來源, 出清價)
INVENTORY = [
    # 午餐（情境 A／B 使用 12:00 觀察）
    ("M001", "11:50", 9, "photo_ai", ""),
    ("M002", "11:50", 14, "photo_ai", ""),
    ("M003", "11:50", 10, "manual", ""),
    ("M004", "11:45", 12, "manual", ""),
    ("M005", "11:45", 6, "manual", ""),
    ("M006", "11:45", 5, "manual", ""),
    ("M007", "11:45", 20, "manual", ""),
    ("M008", "11:55", 25, "photo_ai", ""),
    ("M009", "11:55", 8, "photo_ai", ""),
    ("M010", "11:55", 18, "photo_ai", ""),
    ("M011", "11:20", 10, "manual", ""),  # 刻意設為 40 分鐘前，示範「資料可能不準」
    ("M012", "11:20", 12, "manual", ""),
    ("M013", "11:20", 15, "manual", ""),
    ("M016", "11:40", 6, "photo_ai", ""),
    ("M017", "11:40", 8, "photo_ai", ""),
    ("M018", "11:40", 5, "photo_ai", ""),
    # 晚餐接近打烊（情境 C 使用 19:30 觀察）
    ("M004", "19:20", 4, "manual", "27"),
    ("M005", "19:20", 3, "manual", "34"),
    ("M006", "19:20", 2, "manual", ""),
    ("M007", "19:20", 15, "manual", ""),
    ("M008", "19:20", 7, "photo_ai", "52"),
    ("M009", "19:20", 5, "photo_ai", "45"),
    ("M010", "19:20", 0, "photo_ai", ""),
    ("M011", "19:15", 3, "manual", ""),
    ("M012", "19:15", 6, "manual", ""),
    ("M013", "19:15", 2, "manual", ""),
    ("M014", "19:25", 10, "photo_ai", ""),
    ("M015", "19:25", 8, "photo_ai", ""),
    ("M016", "19:20", 3, "photo_ai", "77"),
    ("M017", "19:20", 4, "photo_ai", "38"),
    ("M018", "19:20", 2, "photo_ai", ""),
]

# 模擬顧客回報：(時間, 匿名代號, store_id, item_id, kind, value)；crowd 的 item_id 留空
REPORTS = [
    # 午餐 12:00
    ("11:56", "demo01", "S001", "M001", "stock", "low"),       # 排骨便當：兩人說快沒了
    ("11:58", "demo02", "S001", "M001", "stock", "low"),
    ("11:57", "demo03", "S001", "", "crowd", "medium"),        # 小樹餐車排 6–10 人
    ("11:59", "demo04", "S001", "", "crowd", "medium"),
    ("11:55", "demo05", "S003", "", "crowd", "long"),          # 自助餐大排長龍
    ("11:58", "demo06", "S002", "", "crowd", "none"),          # 便利商店不用排
    ("11:54", "demo07", "S004", "M011", "stock", "plenty"),    # 店家 11:20 後沒更新，顧客補上
    # 晚餐 19:30
    ("19:24", "demo11", "S004", "M012", "stock", "sold_out"),  # 餛飩麵：兩人回報賣完 → 排除
    ("19:26", "demo12", "S004", "M012", "stock", "sold_out"),
    ("19:27", "demo13", "S003", "M009", "stock", "sold_out"),  # 素食餐盒：只有一人 → 僅提醒
    ("19:25", "demo14", "S005", "", "crowd", "long"),          # 夜行餐車排很長
    ("19:28", "demo15", "S005", "", "crowd", "medium"),
]

MEAL_WINDOWS = [("11:00", "14:00"), ("17:00", "20:30")]
BREAK_PEAKS = {"12:00", "12:10", "12:20", "18:00", "18:10", "18:20"}
# 星期一固定天氣，確保「同星期、同時段、同天氣」的平均值有資料可算
MONDAY_WEATHER = ["sunny", "rainy", "sunny", "cold", "rainy", "sunny", "rainy", "sunny"]


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _slot_multiplier(slot: str) -> float:
    t = _minutes(slot)
    if slot in BREAK_PEAKS:
        return 2.5 if t < _minutes("15:00") else 2.0
    if _minutes("11:00") <= t < _minutes("12:00") or _minutes("17:00") <= t < _minutes("18:00"):
        return 0.6
    if _minutes("12:30") <= t < _minutes("13:10") or _minutes("18:30") <= t < _minutes("19:10"):
        return 1.0
    return 0.45


def _weather_multiplier(weather: str, walk: int, category: str) -> float:
    m = 1.0
    if weather == "rainy":
        m *= 1.5 if walk <= 4 else 0.6   # 下雨時大家擠向近的店
    elif weather == "cold":
        if category == "noodle":
            m *= 1.6
        elif category == "drink":
            m *= 0.7
    return m


def _poisson(rng: random.Random, lam: float) -> int:
    # Knuth 演算法，避免依賴 numpy
    if lam <= 0:
        return 0
    limit, k, p = pow(2.718281828459045, -lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def _slots(open_time: str, close_time: str):
    for start, end in MEAL_WINDOWS:
        t = max(_minutes(start), _minutes(open_time))
        stop = min(_minutes(end), _minutes(close_time))
        while t < stop:
            yield f"{t // 60:02d}:{t % 60:02d}"
            t += 10


def _write(path: Path, header: list[str], rows: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    rng = random.Random(SEED)
    DATA_DIR.mkdir(exist_ok=True)

    _write(DATA_DIR / "stores.csv",
           ["store_id", "store_name", "store_type", "location", "walk_minutes", "open_time", "close_time"],
           STORES)
    _write(DATA_DIR / "menu_items.csv",
           ["item_id", "store_id", "item_name", "category", "price"],
           [row[:5] for row in MENU])

    store_by_id = {s[0]: s for s in STORES}
    sales = []
    monday_index = 0
    start = DEMO_DATE - timedelta(days=HISTORY_DAYS)
    for d in range(HISTORY_DAYS):
        day = start + timedelta(days=d)
        weekday = day.weekday()
        if weekday == 0:
            weather = MONDAY_WEATHER[monday_index % len(MONDAY_WEATHER)]
            monday_index += 1
        else:
            weather = rng.choices(["sunny", "rainy", "cold"], weights=[6, 3, 2])[0]
        day_factor = 0.4 if weekday >= 5 else 1.0
        for item_id, store_id, _, category, _, base in MENU:
            _, _, _, _, walk, open_t, close_t = store_by_id[store_id]
            for slot in _slots(open_t, close_t):
                lam = base * day_factor * _slot_multiplier(slot) * _weather_multiplier(weather, walk, category)
                peak = slot in BREAK_PEAKS and weekday < 5
                sales.append([day.isoformat(), weekday, slot, item_id, weather, peak, _poisson(rng, lam)])
    _write(DATA_DIR / "sales_history.csv",
           ["date", "weekday", "time_slot", "item_id", "weather", "is_break_peak", "sold"],
           sales)

    _write(DATA_DIR / "inventory_log.csv",
           ["item_id", "quantity", "updated_at", "source", "discount_price"],
           [[item, qty, f"{DEMO_DATE.isoformat()} {hhmm}", src, disc]
            for item, hhmm, qty, src, disc in INVENTORY])

    _write(DATA_DIR / "customer_reports.csv",
           ["reported_at", "session_id", "store_id", "item_id", "kind", "value"],
           [[f"{DEMO_DATE.isoformat()} {hhmm}", *rest] for hhmm, *rest in REPORTS])

    print(f"已產生示範資料於 {DATA_DIR}（{len(sales)} 筆銷售紀錄、{len(REPORTS)} 筆模擬顧客回報）")


if __name__ == "__main__":
    main()
