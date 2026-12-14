"""測試中的新功能（實測模式側欄開關打開才顯示）：

1. 總用餐時長：走路 + 排隊 + 等餐（步行時間讀 data/trial/walk.csv，人工建表）
2. 預測 10、20 分鐘後的人潮：歷史推估逐時段往後推，再用現場回報修正
3. 店家數據後台：依學期階段（開學、考前、考試週、考後、假日、寒暑假）統計人潮
4. 回報等級與頭貼：回報越多等級越高，頭貼越能自訂（目前沒有登入，等級只在這次開啟期間有效）

所有推估值都標示來源；沒有真實資料時不假裝有。
"""
from __future__ import annotations

import random
from datetime import date, datetime, timedelta

import pandas as pd

import trial as T

# ---------------------------------------------------------------------------
# 1. 總用餐時長
# ---------------------------------------------------------------------------

WALK_COLUMNS = ["building", "store_id", "minutes", "source"]
# 點餐後到拿到餐點大約要等幾分鐘（推估）：便利商店微波、自助餐打菜、早午餐與餐廳現做
PREP_MINUTES = {"convenience": 1, "buffet": 3, "brunch": 8, "restaurant": 12}


def load_walk(data_dir=T.TRIAL_DIR) -> pd.DataFrame:
    df = T._read(data_dir / "walk.csv", WALK_COLUMNS)
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")
    return df.dropna(subset=["minutes"])


def buildings(walk: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(walk["building"]))


def total_time(ov: pd.DataFrame, walk: pd.DataFrame, building: str, now: datetime,
               road: dict[str, dict] | None = None, prep: dict[str, dict] | None = None) -> pd.DataFrame:
    """在總覽表加上 walk_min、prep_min、total_min、ready_at；依總時長排序（有開的店在前）。

    road＝各段路況（road_status 的結果），有的話會依路況調整走路時間。
    prep＝各店等餐回報（prep_status 的結果），有的話會和推估值加權。
    """
    w = walk[walk["building"] == building].set_index("store_id")["minutes"]
    out = ov.copy()
    out["walk_base"] = out["store_id"].map(w)
    out["walk_factor"] = [walk_factor(a, road or {}) for a in out["area"]] if "area" in out else 1.0
    out["walk_min"] = (out["walk_base"] * out["walk_factor"]).round(1)
    prior = out["store_type"].map(PREP_MINUTES).fillna(5)
    rep = [(prep or {}).get(s, {}) for s in out["store_id"]]
    out["prep_count"] = [p.get("count", 0) for p in rep]
    out["prep_min"] = [round(blend_prep(pr, p.get("median"), p.get("count", 0)), 1) for pr, p in zip(prior, rep)]
    wait = out["wait_min"].astype(float)
    out["total_min"] = out["walk_min"] + wait + out["prep_min"]
    out["ready_at"] = [None if pd.isna(m) else now + timedelta(minutes=float(m)) for m in out["total_min"]]
    out["_o"] = (out["status"] != "open").astype(int)
    out["_t"] = out["total_min"].fillna(999)
    return out.sort_values(["_o", "_t", "store_id"]).drop(columns=["_o", "_t"]).reset_index(drop=True)


def walk_source_text(walk: pd.DataFrame, building: str) -> str:
    src = set(walk.loc[walk["building"] == building, "source"])
    if src <= {"measured"}:
        return "步行時間為實際走過的紀錄"
    return "步行時間目前為推估，待組員實際走一次後更新"


# Google 地圖步行路線連結（一般網址，不需要 API 金鑰）
BUILDING_QUERY = {"管理學院": "國立中央大學 管理學院", "總圖書館": "國立中央大學 總圖書館",
                  "工學院": "國立中央大學 工程一館", "理學院": "國立中央大學 科學一館"}


def maps_walk_url(building: str, store: pd.Series | dict) -> str:
    from urllib.parse import urlencode
    origin = BUILDING_QUERY.get(building, f"國立中央大學 {building}")
    loc = str(store["location"]).split("（")[0]
    dest = f"{store['store_name']} {loc} 中壢區" if store["area"] == "後門" else f"國立中央大學 {store['store_name']}"
    return "https://www.google.com/maps/dir/?" + urlencode(
        {"api": 1, "origin": origin, "destination": dest, "travelmode": "walking"})


# ---------------------------------------------------------------------------
# 路況回報：走過去的路上順不順，會影響走路時間
# ---------------------------------------------------------------------------

ROAD_FILE = "road_reports.csv"
ROAD_SEGMENTS = {"campus_gate": "校內 → 後門", "cross_road": "後門過中央路"}
ROAD_LABELS = {"smooth": "順暢", "busy": "人多", "jammed": "很擠", "rain": "下雨"}
ROAD_ICONS = {"smooth": "🟢", "busy": "🟡", "jammed": "🔴", "rain": "🌧️"}
# 走路時間要乘上的倍率（推估值，待實測調整）
ROAD_FACTOR = {"smooth": 1.0, "busy": 1.15, "jammed": 1.3, "rain": 1.2}
# 每個區域的店，走過去會經過哪幾段路
AREA_SEGMENTS = {"後門": ["campus_gate", "cross_road"], "校內": []}


def load_road(data_dir=T.TRIAL_DIR, file: str = ROAD_FILE) -> pd.DataFrame:
    df = T._read(data_dir / file, ["reported_at", "session_id", "segment", "value"])
    df["reported_at"] = pd.to_datetime(df["reported_at"], format=T.TIME_FMT, errors="coerce")
    df = df.dropna(subset=["reported_at"])
    return df[df["segment"].isin(ROAD_SEGMENTS) & df["value"].isin(ROAD_LABELS)].reset_index(drop=True)


def add_road_report(session_id: str, segment: str, value: str, at: datetime,
                    data_dir=T.TRIAL_DIR, file: str = ROAD_FILE) -> tuple[bool, str]:
    import csv
    if segment not in ROAD_SEGMENTS or value not in ROAD_LABELS:
        return False, "回報內容不正確"
    old = load_road(data_dir, file)
    mine = old[(old["session_id"] == session_id) & (old["segment"] == segment)]
    if ((at - mine["reported_at"]) < pd.Timedelta(minutes=T.REPORT_COOLDOWN)).any():
        return False, f"你在 {T.REPORT_COOLDOWN} 分鐘內回報過這段路了"
    path = data_dir / file
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["reported_at", "session_id", "segment", "value"])
        w.writerow([at.strftime(T.TIME_FMT), session_id, segment, value])
    return True, "謝謝回報路況！"


# ---------------------------------------------------------------------------
# 等餐時間回報：拿到餐的同學回報「點完餐等了幾分鐘」，回報越多越取代推估值
# ---------------------------------------------------------------------------

PREP_FILE = "prep_reports.csv"
PREP_CHOICES = {3: "3 分內", 5: "5 分", 10: "10 分", 15: "15 分", 20: "20 分以上"}
PREP_WINDOW = 60       # 分鐘：只看最近 1 小時（出餐速度變得比排隊慢，所以比其他回報放寬）
PREP_PRIOR_WEIGHT = 3  # 推估值算作 3 筆回報的份量：回報 3 筆時各占一半


def load_prep(data_dir=T.TRIAL_DIR, file: str = PREP_FILE) -> pd.DataFrame:
    df = T._read(data_dir / file, ["reported_at", "session_id", "store_id", "minutes"])
    df["reported_at"] = pd.to_datetime(df["reported_at"], format=T.TIME_FMT, errors="coerce")
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")
    df = df.dropna(subset=["reported_at", "minutes"])
    return df[df["minutes"].isin(list(PREP_CHOICES))].reset_index(drop=True)


def add_prep_report(session_id: str, store_id: str, minutes: int, at: datetime,
                    data_dir=T.TRIAL_DIR, file: str = PREP_FILE) -> tuple[bool, str]:
    import csv
    if minutes not in PREP_CHOICES or not store_id:
        return False, "回報內容不正確"
    old = load_prep(data_dir, file)
    mine = old[(old["session_id"] == session_id) & (old["store_id"] == store_id)]
    if ((at - mine["reported_at"]) < pd.Timedelta(minutes=T.REPORT_COOLDOWN)).any():
        return False, f"你在 {T.REPORT_COOLDOWN} 分鐘內回報過這家店的等餐時間了"
    path = data_dir / file
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["reported_at", "session_id", "store_id", "minutes"])
        w.writerow([at.strftime(T.TIME_FMT), session_id, store_id, minutes])
    return True, "謝謝回報等餐時間！"


def prep_status(prep: pd.DataFrame, now: datetime, window: int = PREP_WINDOW) -> dict[str, dict]:
    """每家店最近的等餐回報：中位數（不怕極端值）與筆數；同一人只算最新一筆。"""
    if prep.empty:
        return {}
    age = (now - prep["reported_at"]).dt.total_seconds() / 60
    df = prep[(age >= 0) & (age <= window)].sort_values("reported_at", kind="stable")
    df = df.groupby(["store_id", "session_id"]).tail(1)
    return {s: {"median": float(g["minutes"].median()), "count": len(g)} for s, g in df.groupby("store_id")}


def blend_prep(prior: float, median: float | None, count: int, k: float = PREP_PRIOR_WEIGHT) -> float:
    """推估值和回報中位數加權：回報越多，越相信回報。"""
    if not count or median is None:
        return float(prior)
    return (prior * k + median * count) / (k + count)


def road_status(road: pd.DataFrame, now: datetime) -> dict[str, dict]:
    """每段路的結論（和其他回報一樣：30 分鐘失效、越新越重要、每人只算最新一筆）。"""
    df = road.rename(columns={"segment": "store_id"}).assign(target="", kind="road", people=None, photo="")
    active = T._active(df, "road", now)
    out = {}
    for seg, g in active.groupby("store_id"):
        w = g.groupby("value")["weight"].sum()
        value = max(w.index, key=lambda v: (round(w[v], 6), ROAD_FACTOR[v]))
        support = g[g["value"] == value]
        out[seg] = {"value": value, "count": len(support), "age": int(support["age"].min())}
    return out


ROAD_BASELINE_FILE = "road_baseline.csv"   # 模擬的「平常哪些時段路上會塞」，等實測回報累積後替換


def load_road_baseline(data_dir=T.TRIAL_DIR, file: str = ROAD_BASELINE_FILE) -> pd.DataFrame:
    df = T._read(data_dir / file, ["segment", "days", "start", "end", "value", "source"])
    return df[df["segment"].isin(ROAD_SEGMENTS) & df["value"].isin(ROAD_LABELS)].reset_index(drop=True)


def road_baseline_status(baseline: pd.DataFrame, now: datetime) -> dict[str, dict]:
    """沒人回報時，依模擬資料推估現在各段路的狀況（平日 / 假日分開）。"""
    day = "weekend" if now.weekday() >= 5 else "weekday"
    hm = now.strftime("%H:%M")
    out = {}
    for _, r in baseline.iterrows():
        if r["days"] in (day, "all") and r["start"] <= hm < r["end"]:
            out[r["segment"]] = {"value": r["value"], "count": 0, "age": None, "simulated": True}
    return out


def road_now(now: datetime, data_dir=T.TRIAL_DIR) -> dict[str, dict]:
    """各段路現在的狀況：有同學回報就用回報，沒有就用模擬推估。"""
    status = road_baseline_status(load_road_baseline(data_dir), now)
    status.update(road_status(load_road(data_dir), now))
    return status


def walk_factor(area: str, status: dict[str, dict]) -> float:
    """依路況調整走路時間；有人回報下雨，所有店都算慢一點。"""
    factor = 1.0
    for seg in AREA_SEGMENTS.get(area, []):
        if seg in status:
            factor *= ROAD_FACTOR[status[seg]["value"]]
    if area not in AREA_SEGMENTS or not AREA_SEGMENTS[area]:
        if any(v["value"] == "rain" for v in status.values()):
            factor *= ROAD_FACTOR["rain"]
    return factor


# ---------------------------------------------------------------------------
# 2. 預測 10、20 分鐘後的人潮
# ---------------------------------------------------------------------------

FORECAST_HORIZONS = (10, 20)
REPORT_EFFECT_HALF_LIFE = 15  # 現場回報和推估的差距，每 15 分鐘縮小一半


def _baseline_people(data: T.TrialData, store_id: str, at: datetime) -> float | None:
    b = T.baseline_level(data.baseline, store_id, at)
    return None if b is None else float(T.CROWD_PEOPLE[b[0]])


def forecast(data: T.TrialData, store: pd.Series | dict, now: datetime,
             horizons: tuple[int, ...] = FORECAST_HORIZONS) -> list[dict]:
    """每個時間點回傳 {minutes, people, wait_min, basis}。

    做法和示範模式 core.py 一樣是「逐時段推算」：先取該時段的歷史推估人數，
    再加上「現場回報 − 現在推估」的差距，差距隨時間衰減（越遠越回到歷史值）。
    """
    service = T.SERVICE_MINUTES.get(store["store_type"], 1.0)
    crowd = T.crowd_from_reports(data.reports, store["store_id"], now)
    base_now = _baseline_people(data, store["store_id"], now)
    delta = None
    if crowd is not None:
        delta = crowd["people"] - (base_now if base_now is not None else crowd["people"])
    out = []
    for h in horizons:
        at = now + timedelta(minutes=h)
        if T.open_status(store, at)[0] != "open":
            out.append({"minutes": h, "people": None, "wait_min": None, "basis": "closed"})
            continue
        base = _baseline_people(data, store["store_id"], at)
        if base is None and crowd is None:
            out.append({"minutes": h, "people": None, "wait_min": None, "basis": "none"})
            continue
        if base is None:  # 沒有歷史資料：只能假設維持現況
            people, basis = crowd["people"], "report"
        elif delta is None:
            people, basis = base, "baseline"
        else:
            people, basis = base + delta * 0.5 ** (h / REPORT_EFFECT_HALF_LIFE), "baseline+report"
        people = max(0.0, people)
        out.append({"minutes": h, "people": people, "wait_min": round(people * service, 1), "basis": basis})
    return out


def trend_icon(now_wait: float | None, later_wait: float | None) -> str:
    if now_wait is None or later_wait is None or pd.isna(now_wait):
        return ""
    if later_wait >= now_wait + 2:
        return "📈"
    if later_wait <= now_wait - 2:
        return "📉"
    return "➡️"


# ---------------------------------------------------------------------------
# 3. 店家數據後台
# ---------------------------------------------------------------------------

CALENDAR_COLUMNS = ["start", "end", "period"]
PERIOD_ORDER = ["剛開學", "期中考前", "期中考週", "期中考後", "期末考前", "期末考週", "寒暑假", "假日", "未分類"]
MIN_DAYS = 14  # 涵蓋天數太少時，統計結果只供參考


def load_calendar(data_dir=T.TRIAL_DIR) -> pd.DataFrame:
    df = T._read(data_dir / "calendar.csv", CALENDAR_COLUMNS)
    df["start"] = pd.to_datetime(df["start"], errors="coerce").dt.date
    df["end"] = pd.to_datetime(df["end"], errors="coerce").dt.date
    return df.dropna(subset=["start", "end"])


def period_of(d: date, calendar: pd.DataFrame) -> str:
    """學期階段。週末一律算「假日」；寒暑假優先於假日。"""
    hit = calendar[(calendar["start"] <= d) & (calendar["end"] >= d)]
    period = hit.iloc[0]["period"] if not hit.empty else "未分類"
    if period != "寒暑假" and d.weekday() >= 5:
        return "假日"
    return period


# 模擬資料的階段倍率：只是為了展示畫面而設的假設值，不是研究結果
_SIM_FACTOR = {"剛開學": 1.25, "期中考前": 1.0, "期中考週": 0.8, "期中考後": 1.1, "期末考前": 1.0,
               "期末考週": 0.8, "寒暑假": 0.3, "假日": 0.5, "未分類": 1.0}


def simulate_history(data: T.TrialData, calendar: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """產生模擬的排隊回報（只存在記憶體，不寫檔），讓後台在沒有長期資料時也能展示。"""
    rng = random.Random(seed)
    if calendar.empty:
        return pd.DataFrame(columns=T.REPORT_COLUMNS)
    start, end = calendar["start"].min(), calendar["end"].max()
    # 先整理成字典查表，避免每一格都篩一次 DataFrame
    base_map = {(r.store_id, r.weekday, r.time_slot): float(T.CROWD_PEOPLE[r.level])
                for r in data.baseline.itertuples() if r.level in T.CROWD_PEOPLE}
    slots = sorted(set(data.baseline["time_slot"]))
    stores = [s for _, s in data.stores.iterrows()]
    rows = []
    d = start
    while d <= end:
        factor = _SIM_FACTOR[period_of(d, calendar)]
        for s in stores:
            for slot in slots:
                at = datetime.combine(d, datetime.strptime(slot, "%H:%M").time())
                base = base_map.get((s["store_id"], str(d.weekday()), slot),
                                    base_map.get((s["store_id"], "all", slot)))
                if base is None or T.open_status(s, at)[0] != "open":
                    continue
                people = max(0, round(base * factor * rng.uniform(0.6, 1.4)))
                rows.append({"reported_at": at, "session_id": "sim", "store_id": s["store_id"], "target": "",
                             "kind": "crowd", "value": _level(people), "people": people, "photo": ""})
        d += timedelta(days=1)
    return pd.DataFrame(rows, columns=T.REPORT_COLUMNS)


def _level(people: float) -> str:
    if people < 1:
        return "none"
    if people <= 5:
        return "short"
    if people <= 10:
        return "medium"
    return "long"


def crowd_by_period(reports: pd.DataFrame, calendar: pd.DataFrame, store_id: str) -> pd.DataFrame:
    """某家店各學期階段的平均排隊人數、回報筆數、涵蓋天數，以及和整體平均相比的差異。"""
    df = reports[(reports["kind"] == "crowd") & (reports["store_id"] == store_id)].copy()
    cols = ["period", "avg_people", "reports", "days", "vs_all"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["people"] = df["people"].where(df["people"].notna(), df["value"].map(T.CROWD_PEOPLE)).astype(float)
    df["date"] = pd.to_datetime(df["reported_at"]).dt.date
    df["period"] = [period_of(x, calendar) for x in df["date"]]
    overall = df["people"].mean()
    g = df.groupby("period").agg(avg_people=("people", "mean"), reports=("people", "size"),
                                 days=("date", "nunique")).reset_index()
    g["vs_all"] = (g["avg_people"] / overall - 1) if overall > 0 else 0.0
    g["_o"] = g["period"].map({p: i for i, p in enumerate(PERIOD_ORDER)})
    return g.sort_values("_o").drop(columns="_o")[cols].reset_index(drop=True)


def crowd_by_slot(reports: pd.DataFrame, calendar: pd.DataFrame, store_id: str) -> pd.DataFrame:
    """列＝30 分鐘時段，欄＝學期階段，值＝平均排隊人數。"""
    df = reports[(reports["kind"] == "crowd") & (reports["store_id"] == store_id)].copy()
    if df.empty:
        return pd.DataFrame()
    df["people"] = df["people"].where(df["people"].notna(), df["value"].map(T.CROWD_PEOPLE)).astype(float)
    at = pd.to_datetime(df["reported_at"])
    df["slot"] = [T._slot(x) for x in at]
    df["period"] = [period_of(x.date(), calendar) for x in at]
    t = df.pivot_table(index="slot", columns="period", values="people", aggfunc="mean")
    return t[[p for p in PERIOD_ORDER if p in t.columns]].round(1)


def prep_advice(by_period: pd.DataFrame) -> list[str]:
    """和整體平均差 15% 以上的階段，給備料方向。"""
    tips = []
    for _, r in by_period.iterrows():
        if r["vs_all"] >= 0.15:
            tips.append(f"{r['period']}：人潮比平常多約 {r['vs_all']:.0%}，建議多備料、增加尖峰人手")
        elif r["vs_all"] <= -0.15:
            tips.append(f"{r['period']}：人潮比平常少約 {-r['vs_all']:.0%}，可以少備一些，減少剩食")
    return tips


# ---------------------------------------------------------------------------
# 4. 回報等級與頭貼：看「回報次數」也看「準確率」
# ---------------------------------------------------------------------------

MATCH_WINDOW = 15  # 分鐘：前後 15 分鐘內有別人回報同一個項目，才拿來比對

# 各種回報的嚴重程度，差一級以內算吻合（例如「排 1–5 人」和「排 6–10 人」）
_ORDER = {"crowd": {"none": 0, "short": 1, "medium": 2, "long": 3},
          "shelf": {"plenty": 0, "few": 1, "empty": 2},
          "stock": {"plenty": 0, "low": 1, "sold_out": 2}}


def accuracy_stats(reports: pd.DataFrame, session_id: str, window: int = MATCH_WINDOW) -> dict:
    """回傳 {count 回報數, checked 可比對數, matched 吻合數, accuracy 準確率或 None}。

    可比對＝前後 window 分鐘內，有「別人」回報同一家店、同一個項目；
    吻合＝和那些人多數的答案相同或只差一級。沒人可比對的回報不算對也不算錯。
    """
    mine = reports[reports["session_id"] == session_id]
    others = reports[reports["session_id"] != session_id]
    checked = matched = 0
    for r in mine.itertuples():
        near = others[(others["store_id"] == r.store_id) & (others["target"] == r.target)
                      & (others["kind"] == r.kind)
                      & ((others["reported_at"] - r.reported_at).abs() <= pd.Timedelta(minutes=window))]
        if near.empty:
            continue
        order = _ORDER[r.kind]
        consensus = near["value"].map(order).median()
        checked += 1
        matched += abs(order[r.value] - consensus) <= 1
    return {"count": len(mine), "checked": checked, "matched": matched,
            "accuracy": matched / checked if checked else None}


# (名稱, 徽章, 最少回報數, 最少可比對數, 最低準確率, 頭貼外框顏色, 外框寬度)
TIERS = [
    ("新手雷達", "🔰", 0, 0, 0.0, "#9aa0a6", 3),
    ("銅雷達", "🥉", 5, 0, 0.0, "#b0703c", 4),
    ("銀雷達", "🥈", 15, 3, 0.70, "#a9b4c2", 5),
    ("金雷達", "🥇", 30, 5, 0.80, "#e0b43a", 6),
    ("鑽石雷達", "💎", 60, 10, 0.90, "#5ec8f2", 7),
]
# 我們設計的頭貼角色：每升一級解鎖更高級的食物（順序＝解鎖順序）
CHARACTERS = {"onigiri": "白飯糰", "bento": "便當", "ramen": "豪華拉麵", "steak": "鐵板牛排", "sushi": "金箔握壽司"}


def tier_of(stats: dict) -> dict:
    """依回報數與準確率決定等級；準確率還沒有足夠的比對資料時，最多只能到銅雷達。"""
    idx = 0
    for i, (_, _, need, need_checked, need_acc, _, _) in enumerate(TIERS):
        acc_ok = need_acc == 0 or (stats["checked"] >= need_checked and (stats["accuracy"] or 0) >= need_acc)
        if stats["count"] >= need and acc_ok:
            idx = i
    name, badge, *_ = TIERS[idx]
    nxt = TIERS[idx + 1] if idx + 1 < len(TIERS) else None
    hint = None
    if nxt:
        parts = []
        if stats["count"] < nxt[2]:
            parts.append(f"再回報 {nxt[2] - stats['count']} 次")
        if nxt[4] and stats["checked"] < nxt[3]:
            parts.append(f"再累積 {nxt[3] - stats['checked']} 次能和別人比對的回報")
        if nxt[4] and (stats["accuracy"] or 0) < nxt[4]:
            parts.append(f"準確率達到 {nxt[4]:.0%}")
        hint = f"升到{nxt[1]} {nxt[0]}：" + "、".join(parts)
    return {"index": idx, "name": name, "badge": badge, "next_hint": hint,
            "frames": [t[5] for t in TIERS[:idx + 1]], "frame_names": [t[0] for t in TIERS[:idx + 1]],
            "characters": list(CHARACTERS)[:idx + 1]}


def _sparkle(x: float, y: float, r: float, color: str) -> str:
    return (f'<path d="M{x} {y - r} Q{x} {y} {x + r} {y} Q{x} {y} {x} {y + r} '
            f'Q{x} {y} {x - r} {y} Q{x} {y} {x} {y - r} Z" fill="{color}"/>')


def _face(x: float, y: float, eye: str = "#333", mouth: str = "#333", sclera: str | None = None) -> str:
    """可愛的臉：x 是兩眼中點，y 是眼睛高度。"""
    out = ""
    for ex in (x - 4, x + 4):
        if sclera:
            out += f'<circle cx="{ex}" cy="{y}" r="2.8" fill="{sclera}"/>'
        out += f'<circle cx="{ex}" cy="{y}" r="{1.4 if sclera else 2.3}" fill="{eye}"/>'
    return out + (f'<path d="M{x - 3.5} {y + 5} q3.5 3.5 7 0" stroke="{mouth}" stroke-width="1.8" '
                  'fill="none" stroke-linecap="round"/>')


_FOODS = {
    # 新手：只有白飯和一片海苔
    "onigiri": ('<path d="M36 17 L56 53 Q36 60 16 53 Z" fill="#FFFFFF" stroke="#D8D8D8" stroke-width="1.5" '
                'stroke-linejoin="round"/><rect x="27" y="47" width="18" height="10" rx="2" fill="#2F4F3A"/>'
                + _face(36, 39)),
    # 銅：便當，梅子飯＋玉子燒＋花椰菜
    "bento": ('<rect x="12" y="24" width="48" height="34" rx="6" fill="#B03A2E"/>'
              '<rect x="16" y="28" width="40" height="26" rx="3" fill="#FDF2E9"/>'
              '<line x1="38" y1="28" x2="38" y2="54" stroke="#E8D5C0" stroke-width="1.5"/>'
              '<circle cx="27" cy="33" r="2.6" fill="#C0392B"/>'
              '<rect x="41" y="31" width="12" height="8" rx="2" fill="#F5C542" stroke="#D9A400"/>'
              '<circle cx="45" cy="47" r="4.5" fill="#3E8E41"/><circle cx="50" cy="45" r="3.8" fill="#4CA84F"/>'
              + _face(27, 42)),
    # 銀：拉麵，叉燒＋溏心蛋＋海苔＋熱氣
    "ramen": ('<path d="M27 21 q-3 -4 0 -8 M36 19 q-3 -4 0 -8 M45 21 q-3 -4 0 -8" stroke="#B8C2CC" '
              'stroke-width="2" fill="none" stroke-linecap="round"/>'
              '<path d="M10 33 h52 q-2 25 -26 25 q-24 0 -26 -25 z" fill="#C8463F"/>'
              '<path d="M14 40 h44" stroke="#E9C46A" stroke-width="2" stroke-dasharray="4 3"/>'
              '<ellipse cx="36" cy="33" rx="26" ry="6" fill="#F3C77A"/>'
              '<rect x="30" y="20" width="7" height="13" rx="1" fill="#2F4F3A" transform="rotate(-12 33 27)"/>'
              '<circle cx="24" cy="32" r="5" fill="#E9A8A2" stroke="#B85C57" stroke-width="1.2"/>'
              '<ellipse cx="47" cy="32" rx="6" ry="4.3" fill="#FFFFFF"/><circle cx="47" cy="32" r="2.6" fill="#F5A623"/>'
              + _face(36, 47, sclera="#FFFFFF", mouth="#FFFFFF")),
    # 金：鐵板牛排，木盤＋鐵板＋烤痕＋配菜＋滋滋聲
    "steak": ('<path d="M22 19 q2 -3 0 -6 M30 17 q2 -3 0 -6 M50 19 q2 -3 0 -6" stroke="#FFFFFF" '
              'stroke-width="2" fill="none" stroke-linecap="round"/>'
              '<ellipse cx="36" cy="48" rx="29" ry="14" fill="#8B5A2B"/>'
              '<ellipse cx="36" cy="44" rx="26" ry="14" fill="#3A3A3A"/>'
              '<path d="M16 42 q2 -15 19 -15 q19 0 19 13 q0 10 -19 10 q-19 0 -19 -8z" fill="#8B3A1E" '
              'stroke="#5E2410" stroke-width="1.5"/>'
              '<path d="M22 34 l8 8 M30 31 l10 10 M40 30 l8 8" stroke="#4A1A0A" stroke-width="2" stroke-linecap="round"/>'
              '<circle cx="54" cy="51" r="3.2" fill="#4CA84F"/><circle cx="49" cy="54" r="2.4" fill="#F5C542"/>'
              '<circle cx="53" cy="56" r="2.2" fill="#F5C542"/>'
              + _face(35, 39, sclera="#FFF3D6", eye="#222", mouth="#FFF3D6")),
    # 鑽石：黑漆金邊壽司台＋鮭魚、鮪魚握壽司＋金箔
    "sushi": ('<rect x="9" y="42" width="54" height="13" rx="3" fill="#161616" stroke="#D4AF37" stroke-width="1.8"/>'
              '<rect x="14" y="55" width="5" height="4" fill="#161616"/><rect x="53" y="55" width="5" height="4" fill="#161616"/>'
              '<rect x="13" y="34" width="22" height="10" rx="5" fill="#FFFFFF"/>'
              '<rect x="11" y="27" width="26" height="11" rx="5.5" fill="#F58A4B"/>'
              '<path d="M16 29 l3 7 M22 28 l3 8 M28 28 l3 8" stroke="#FFD9C2" stroke-width="1.6"/>'
              '<rect x="38" y="35" width="20" height="9" rx="4.5" fill="#FFFFFF"/>'
              '<rect x="36" y="28" width="24" height="10" rx="5" fill="#C7303A"/>'
              '<path d="M46 29 l4 1 l-1 3 l-4 -1z M52 31 l3 0 l-1 3 l-3 -1z M20 27 l4 -1 l0 3 l-3 1z" fill="#E8C547"/>'
              '<circle cx="58" cy="49" r="2.2" fill="#F26B1D"/><circle cx="54" cy="49" r="2.2" fill="#F26B1D"/>'
              '<circle cx="56" cy="46" r="2.2" fill="#F26B1D"/>'
              + _face(24, 32, eye="#5A1E00", mouth="#5A1E00")),
}

# 外框：(背景, 外框顏色清單（漸層）, 寬度, 雙框, 星光數, 皇冠)
_FRAMES = [
    ("#F4F1EA", ["#B8BEC4"], 2, False, 0, False),
    ("#FFF3E6", ["#C98545", "#8A5426"], 4, False, 0, False),
    ("#F2F5F8", ["#F4F7FA", "#8E9AA8"], 5, False, 1, False),
    ("#FFF6D6", ["#FFE27A", "#C8901A"], 6, True, 2, False),
    ("#2B2350", ["#7FE3FF", "#A98BFF", "#5EC8F2"], 6, True, 4, True),
]
_SPARKS = [(60, 14, 5), (12, 18, 4), (63, 56, 4), (9, 52, 3.5)]


def avatar_svg(character: str, tier_index: int, size: int = 72) -> str:
    """我們自己設計的頭貼（純 SVG，不用外部圖片）。

    食物越高級代表等級越高（白飯糰 → 便當 → 拉麵 → 牛排 → 金箔握壽司）；
    外框也跟著升級：顏色、漸層、雙框、星光，鑽石還有皇冠。
    """
    bg, colors, width, double, sparks, crown = _FRAMES[tier_index]
    gid = f"mr{tier_index}{character}"
    stops = "".join(f'<stop offset="{i / max(len(colors) - 1, 1):.2f}" stop-color="{c}"/>'
                    for i, c in enumerate(colors))
    ring = f"url(#{gid})" if len(colors) > 1 else colors[0]
    r = 34 - width / 2 - (3 if double else 0)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 72 72">',
           f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="1" y2="1">{stops}</linearGradient></defs>',
           f'<circle cx="36" cy="36" r="{r}" fill="{bg}" stroke="{ring}" stroke-width="{width}"/>']
    if double:
        out.append(f'<circle cx="36" cy="36" r="34.5" fill="none" stroke="{ring}" stroke-width="1.5"/>')
    out.append(_FOODS[character])
    spark_color = "#FFFFFF" if tier_index == 4 else "#E8B923"
    out += [_sparkle(x, y, s, spark_color) for x, y, s in _SPARKS[:sparks]]
    if crown:
        out.append('<path d="M27 11 L29.5 3 L33 8 L36 1 L39 8 L42.5 3 L45 11 Z" fill="#FFD54A" '
                   'stroke="#B8860B" stroke-width="1" stroke-linejoin="round"/><circle cx="36" cy="7.5" r="1.6" fill="#5EC8F2"/>')
    out.append("</svg>")
    return "".join(out)
