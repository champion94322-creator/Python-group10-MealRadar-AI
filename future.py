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


def total_time(ov: pd.DataFrame, walk: pd.DataFrame, building: str, now: datetime) -> pd.DataFrame:
    """在總覽表加上 walk_min、prep_min、total_min、ready_at；依總時長排序（有開的店在前）。"""
    w = walk[walk["building"] == building].set_index("store_id")["minutes"]
    out = ov.copy()
    out["walk_min"] = out["store_id"].map(w)
    out["prep_min"] = out["store_type"].map(PREP_MINUTES).fillna(5)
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
# 4. 回報等級與頭貼
# ---------------------------------------------------------------------------

# (最少回報數, 等級名稱, 可用頭貼, 可以自己上傳)
LEVELS = [
    (0, "Lv1 新手回報員", ["🙂"], False),
    (5, "Lv2 熱心同學", ["🙂", "😋", "🍙", "🍱", "🥪", "🍜"], False),
    (15, "Lv3 排隊偵探", ["🙂", "😋", "🍙", "🍱", "🥪", "🍜", "🕵️", "🦉", "🐿️", "🚀"], False),
    (30, "Lv4 MealRadar 大使", ["🙂", "😋", "🍙", "🍱", "🥪", "🍜", "🕵️", "🦉", "🐿️", "🚀", "👑", "🌟"], True),
]


def report_count(reports: pd.DataFrame, session_id: str) -> int:
    return int((reports["session_id"] == session_id).sum())


def level_of(count: int) -> dict:
    idx = max(i for i, lv in enumerate(LEVELS) if count >= lv[0])
    need, name, avatars, upload = LEVELS[idx]
    nxt = LEVELS[idx + 1] if idx + 1 < len(LEVELS) else None
    return {"index": idx, "name": name, "avatars": avatars, "upload": upload,
            "next_name": nxt[1] if nxt else None, "to_next": nxt[0] - count if nxt else 0,
            "progress": 1.0 if not nxt else (count - need) / (nxt[0] - need)}
