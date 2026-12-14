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


def _reports(rows):
    """rows：(幾分鐘, 匿名代號, 店家, 項目, 種類, 值)"""
    base = datetime(2026, 12, 14, 12, 0)
    return pd.DataFrame([{"reported_at": base + pd.Timedelta(minutes=m), "session_id": s, "store_id": st,
                          "target": t, "kind": k, "value": v, "people": None, "photo": ""}
                         for m, s, st, t, k, v in rows])


def test_accuracy_counts_only_reports_others_can_confirm():
    r = _reports([
        (0, "me", "T09", "", "crowd", "long"), (3, "a", "T09", "", "crowd", "medium"),     # 差一級：相符
        (10, "me", "T01", "bento", "shelf", "empty"), (12, "b", "T01", "bento", "shelf", "plenty"),  # 差兩級
        (20, "me", "T08", "", "crowd", "none"),                                              # 沒人可比對
        (40, "me", "T10", "", "crowd", "short"), (70, "c", "T10", "", "crowd", "short"),     # 超過 15 分鐘
    ])
    s = F.accuracy_stats(r, "me")
    assert (s["count"], s["checked"], s["matched"]) == (4, 2, 1) and s["accuracy"] == 0.5


def test_no_comparable_reports_means_unknown_accuracy():
    s = F.accuracy_stats(_reports([(0, "me", "T09", "", "crowd", "long")]), "me")
    assert s["accuracy"] is None and s["checked"] == 0


@pytest.mark.parametrize("count,checked,acc,tier", [
    (0, 0, None, "新手雷達"), (4, 0, None, "新手雷達"), (5, 0, None, "銅雷達"),
    (20, 0, None, "銅雷達"),            # 次數夠，但沒有可比對的回報：卡在銅
    (20, 3, 0.6, "銅雷達"),             # 準確率不夠
    (20, 3, 0.7, "銀雷達"), (40, 5, 0.85, "金雷達"), (40, 5, 0.75, "銀雷達"),
    (80, 12, 0.95, "鑽石雷達"), (80, 9, 0.95, "金雷達"),
])
def test_tiers_need_count_and_accuracy(count, checked, acc, tier):
    t = F.tier_of({"count": count, "checked": checked, "matched": 0, "accuracy": acc})
    assert t["name"] == tier


def test_newbie_only_default_avatar_and_frames_unlock():
    t0 = F.tier_of({"count": 0, "checked": 0, "matched": 0, "accuracy": None})
    assert t0["characters"] == ["onigiri"] and len(t0["frames"]) == 1 and "再回報 5 次" in t0["next_hint"]
    t3 = F.tier_of({"count": 40, "checked": 5, "matched": 5, "accuracy": 1.0})
    assert len(t3["characters"]) == 4 and len(t3["frames"]) == 4


@pytest.mark.parametrize("character", list(F.CHARACTERS))
def test_avatar_svg_is_self_contained(character):
    svg = F.avatar_svg(character, 4)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "http" not in svg.replace('xmlns="http://www.w3.org/2000/svg"', "") and "<script" not in svg


def test_maps_url_is_walking_directions():
    from urllib.parse import parse_qs, urlparse
    stores = T.load_trial().stores.set_index("store_id")
    s = stores.loc["T09"].copy(); s["store_id"] = "T09"
    q = parse_qs(urlparse(F.maps_walk_url("管理學院", s)).query)
    assert q["travelmode"] == ["walking"] and "管理學院" in q["origin"][0] and "白鬍子" in q["destination"][0]


def test_road_reports_cooldown_and_status(tmp_path):
    t = datetime(2026, 12, 14, 12, 0)
    assert F.add_road_report("a", "cross_road", "jammed", t, tmp_path)[0]
    assert not F.add_road_report("a", "cross_road", "smooth", t + pd.Timedelta(minutes=2), tmp_path)[0]
    assert F.add_road_report("b", "cross_road", "jammed", t + pd.Timedelta(minutes=3), tmp_path)[0]
    assert not F.add_road_report("c", "nowhere", "jammed", t, tmp_path)[0]
    st = F.road_status(F.load_road(tmp_path), t + pd.Timedelta(minutes=5))
    assert st["cross_road"]["value"] == "jammed" and st["cross_road"]["count"] == 2
    assert F.road_status(F.load_road(tmp_path), t + pd.Timedelta(minutes=40)) == {}   # 30 分鐘後失效


def test_walk_factor_by_area():
    status = {"cross_road": {"value": "jammed"}, "campus_gate": {"value": "busy"}}
    assert F.walk_factor("後門", status) == pytest.approx(1.3 * 1.15)
    assert F.walk_factor("校內", status) == 1.0
    assert F.walk_factor("校內", {"campus_gate": {"value": "rain"}}) == pytest.approx(1.2)
    assert F.walk_factor("後門", {}) == 1.0


def test_total_time_uses_road_factor(data):
    ov = T.store_overview(data, T.DEMO_NOW, set())
    road = {"cross_road": {"value": "jammed"}}
    out = F.total_time(ov, F.load_walk(), "管理學院", T.DEMO_NOW, road).set_index("store_id")
    assert out.loc["T09", "walk_min"] == pytest.approx(out.loc["T09", "walk_base"] * 1.3, abs=0.05)
    assert out.loc["T04", "walk_min"] == out.loc["T04", "walk_base"]     # 校內的店不經過中央路


def test_phone_mpo_jpeg_is_accepted():
    """Samsung 等手機拍的 .jpeg 其實是 MPO 格式，不能被擋掉，而且要能正常模糊。"""
    from io import BytesIO

    from PIL import Image

    import trial as T
    buf = BytesIO()
    Image.new("RGB", (800, 600)).save(buf, "MPO", save_all=True, append_images=[Image.new("RGB", (160, 120))])
    assert T.check_image(buf.getvalue()) is None
    jpeg, _, err = T.prepare_photo(buf.getvalue())
    assert jpeg and err is None


def test_blend_prep_trusts_reports_more_as_they_grow():
    assert F.blend_prep(12, None, 0) == 12
    assert F.blend_prep(12, 20, 3) == 16              # 3 筆回報：推估和回報各占一半
    assert F.blend_prep(12, 20, 9) == 18              # 9 筆：回報占 75%


def test_prep_report_cooldown_median_and_window(tmp_path):
    from datetime import datetime, timedelta
    t0 = datetime(2026, 12, 14, 12, 0)
    assert F.add_prep_report("a", "T07", 20, t0, tmp_path)[0]
    assert not F.add_prep_report("a", "T07", 10, t0 + timedelta(minutes=2), tmp_path)[0]   # 冷卻中
    assert F.add_prep_report("b", "T07", 10, t0 + timedelta(minutes=1), tmp_path)[0]
    assert F.add_prep_report("c", "T07", 15, t0 + timedelta(minutes=1), tmp_path)[0]
    assert not F.add_prep_report("d", "T07", 7, t0, tmp_path)[0]                         # 不在選項裡
    st = F.prep_status(F.load_prep(tmp_path), t0 + timedelta(minutes=5))
    assert st["T07"] == {"median": 15.0, "count": 3}
    assert F.prep_status(F.load_prep(tmp_path), t0 + timedelta(minutes=F.PREP_WINDOW + 5)) == {}


def test_total_time_uses_prep_reports():
    import pandas as pd
    from datetime import datetime
    ov = pd.DataFrame({"store_id": ["S1"], "store_type": ["restaurant"], "area": ["校內"],
                       "wait_min": [4.0], "status": ["open"]})
    walk = pd.DataFrame({"building": ["管理學院"], "store_id": ["S1"], "minutes": [5.0], "source": ["estimate"]})
    now = datetime(2026, 12, 14, 12, 0)
    base = F.total_time(ov, walk, "管理學院", now).iloc[0]
    assert base["prep_min"] == 12 and base["prep_count"] == 0
    out = F.total_time(ov, walk, "管理學院", now, prep={"S1": {"median": 20.0, "count": 3}}).iloc[0]
    assert out["prep_min"] == 16 and out["prep_count"] == 3 and out["total_min"] == 5 + 4 + 16


def test_road_baseline_fills_in_when_nobody_reports(tmp_path):
    from datetime import datetime
    (tmp_path / F.ROAD_BASELINE_FILE).write_text(
        "segment,days,start,end,value,source\ncross_road,weekday,12:05,12:25,jammed,simulated\n", encoding="utf-8")
    mon_noon, sat_noon = datetime(2026, 12, 14, 12, 10), datetime(2026, 12, 19, 12, 10)
    st = F.road_now(mon_noon, tmp_path)
    assert st["cross_road"]["value"] == "jammed" and st["cross_road"]["simulated"]
    assert F.walk_factor("後門", st) == F.ROAD_FACTOR["jammed"]
    assert F.road_now(sat_noon, tmp_path) == {}                     # 假日不套平日的模擬
    assert F.road_now(datetime(2026, 12, 14, 12, 30), tmp_path) == {}
    F.add_road_report("u1", "cross_road", "smooth", mon_noon, tmp_path)
    st = F.road_now(mon_noon, tmp_path)                             # 有人回報就以回報為準
    assert st["cross_road"]["value"] == "smooth" and not st["cross_road"].get("simulated")


def test_real_road_baseline_file_is_valid():
    b = F.load_road_baseline()
    assert len(b) > 0 and (b["start"] < b["end"]).all()
