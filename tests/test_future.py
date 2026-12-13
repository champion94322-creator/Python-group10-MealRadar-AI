"""測試中的新功能：總用餐時長、人潮預測、店家後台統計、回報等級。"""
from datetime import date, datetime

import pandas as pd
import pytest

import future as F
import trial as T

MON_NOON = datetime(2026, 12, 14, 12, 0)


@pytest.fixture(scope="module")
def data():
    return T.load_trial("demo_reports.csv")


@pytest.fixture(scope="module")
def empty():
    d = T.load_trial("demo_reports.csv")
    d.reports = d.reports.iloc[0:0]
    return d


def test_walk_and_calendar_files_cover_every_store():
    walk = F.load_walk()
    stores = set(T.load_trial().stores["store_id"])
    for b in F.buildings(walk):
        assert set(walk.loc[walk["building"] == b, "store_id"]) == stores
    assert not F.load_calendar().empty


def test_total_time_adds_walk_wait_prep_and_sorts(data):
    ov = T.store_overview(data, T.DEMO_NOW, set())
    out = F.total_time(ov, F.load_walk(), "管理學院", T.DEMO_NOW)
    open_ = out[out["status"] == "open"].dropna(subset=["total_min"])
    r = open_.iloc[0]
    assert r["total_min"] == pytest.approx(r["walk_min"] + r["wait_min"] + r["prep_min"])
    assert list(open_["total_min"]) == sorted(open_["total_min"])
    assert out[out["status"] != "open"].index.min() > open_.index.max()


def test_near_store_with_queue_can_lose_to_far_store_without(data):
    ov = pd.DataFrame([
        {"store_id": "A", "store_type": "convenience", "status": "open", "wait_min": 5.0},
        {"store_id": "B", "store_type": "convenience", "status": "open", "wait_min": 0.0},
    ])
    walk = pd.DataFrame({"building": ["X", "X"], "store_id": ["A", "B"], "minutes": [1.0, 3.0],
                         "source": ["estimate"] * 2})
    out = F.total_time(ov, walk, "X", MON_NOON)
    assert list(out["store_id"]) == ["B", "A"]


def test_forecast_without_reports_follows_baseline(empty):
    store = empty.stores.set_index("store_id").loc["T09"].copy()
    store["store_id"] = "T09"
    fc = F.forecast(empty, store, MON_NOON)
    for f in fc:
        b = T.baseline_level(empty.baseline, "T09", MON_NOON + pd.Timedelta(minutes=f["minutes"]))
        assert f["basis"] == "baseline"
        assert f["people"] == T.CROWD_PEOPLE[b[0]]


def test_forecast_report_effect_decays(data):
    store = data.stores.set_index("store_id").loc["T08"].copy()   # 大嗑：回報不用排，推估是普通
    store["store_id"] = "T08"
    fc = F.forecast(data, store, T.DEMO_NOW, horizons=(0, 10, 20))
    base = [F._baseline_people(data, "T08", T.DEMO_NOW + pd.Timedelta(minutes=h)) for h in (0, 10, 20)]
    gaps = [abs(f["people"] - b) for f, b in zip(fc, base)]
    assert gaps[0] > gaps[1] > gaps[2]
    assert all(f["basis"] == "baseline+report" for f in fc)


def test_forecast_marks_closing_time(empty):
    store = empty.stores.set_index("store_id").loc["T10"].copy()   # 竹香 13:30 休息
    store["store_id"] = "T10"
    fc = F.forecast(empty, store, datetime(2026, 12, 14, 13, 20))
    assert fc[0]["basis"] == "closed" and fc[0]["wait_min"] is None


def test_period_of_weekend_and_vacation():
    cal = F.load_calendar()
    assert F.period_of(date(2026, 11, 4), cal) == "期中考週"   # 週三
    assert F.period_of(date(2026, 11, 7), cal) == "假日"       # 週六
    assert F.period_of(date(2027, 1, 16), cal) == "寒暑假"     # 寒假的週六仍算寒暑假
    assert F.period_of(date(2030, 1, 2), cal) == "未分類"


def test_dashboard_stats_and_advice(data):
    cal = F.load_calendar()
    sim = F.simulate_history(data, cal)
    assert not sim.empty and (sim["session_id"] == "sim").all()
    by = F.crowd_by_period(sim, cal, "T09")
    assert {"剛開學", "寒暑假", "假日"} <= set(by["period"])
    vac = by.set_index("period").loc["寒暑假", "vs_all"]
    assert vac < -0.15
    assert any("寒暑假" in t and "少" in t for t in F.prep_advice(by))
    assert not F.crowd_by_slot(sim, cal, "T09").empty


def test_dashboard_empty_store(empty):
    assert F.crowd_by_period(empty.reports, F.load_calendar(), "T09").empty


@pytest.mark.parametrize("count,name,upload", [(0, "Lv1", False), (4, "Lv1", False), (5, "Lv2", False),
                                               (15, "Lv3", False), (30, "Lv4", True), (99, "Lv4", True)])
def test_levels(count, name, upload):
    lv = F.level_of(count)
    assert lv["name"].startswith(name) and lv["upload"] is upload
    assert 0 <= lv["progress"] <= 1


def test_report_count(data):
    assert F.report_count(data.reports, "demo05") == 2
    assert F.report_count(data.reports, "nobody") == 0
