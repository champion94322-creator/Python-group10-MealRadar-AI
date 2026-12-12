"""實測模式（trial.py）與照片辨識解析的測試。"""
from datetime import date, datetime, time
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

import trial as T
from vision import analyze_crowd, parse_json

MON_1210 = datetime(2026, 12, 14, 12, 10)


@pytest.fixture
def tdir(tmp_path: Path) -> Path:
    for f in ["stores.csv", "menu.csv", "baseline.csv", "sellout.csv"]:
        shutil.copy(T.TRIAL_DIR / f, tmp_path / f)
    return tmp_path


def store(**hours):
    return {d: hours.get(d, "") for d in T.WEEKDAYS}


# ---------------------------------------------------------------- 營業時間

def test_hours_closed_on_monday():
    s = store(tue="11:30-13:30")
    assert T.open_status(s, MON_1210)[0] == "closed_today"


def test_hours_two_spans_and_gap():
    s = store(mon="11:00-14:00 16:00-20:40")
    assert T.open_status(s, MON_1210) == ("open", "營業到 14:00")
    assert T.open_status(s, datetime(2026, 12, 14, 15, 0)) == ("closed", "16:00 開始營業")
    assert T.open_status(s, datetime(2026, 12, 14, 21, 0)) == ("closed", "今天已打烊")


def test_hours_cross_midnight_uses_previous_day():
    s = store(sun="07:00-01:00", mon="07:00-01:00")
    assert T.open_status(s, datetime(2026, 12, 14, 0, 30))[0] == "open"   # 週日營業延續到週一凌晨
    assert T.open_status(s, datetime(2026, 12, 14, 3, 0))[0] == "closed"


def test_hours_24h_and_bad_format():
    assert T.open_status(store(mon="24h"), MON_1210) == ("open", "24 小時營業")
    with pytest.raises(ValueError):
        T.parse_hours("11點-14點")


# ---------------------------------------------------------------- 等候時間來源

def test_baseline_used_when_no_reports(tdir):
    d = T.load_trial(data_dir=tdir)
    ov = T.store_overview(d, MON_1210, set()).set_index("store_id")
    assert ov.loc["T09", "source"] == "baseline"
    assert "實際情況請親自確認" in ov.loc["T09", "source_text"]
    assert ov.loc["T09", "wait_min"] == T.CROWD_PEOPLE["long"] * T.SERVICE_MINUTES["restaurant"]


def test_reports_override_baseline(tdir):
    T.add_report("a", "T09", "", "crowd", "none", datetime(2026, 12, 14, 12, 5), data_dir=tdir)
    ov = T.store_overview(T.load_trial(data_dir=tdir), MON_1210, set()).set_index("store_id")
    assert ov.loc["T09", "source"] == "report"
    assert ov.loc["T09", "wait_min"] == 0


def test_photo_people_count_used(tdir):
    T.add_report("a", "T10", "", "crowd", "medium", datetime(2026, 12, 14, 12, 5), people=7, data_dir=tdir)
    ov = T.store_overview(T.load_trial(data_dir=tdir), MON_1210, set()).set_index("store_id")
    assert ov.loc["T10", "people"] == 7
    assert ov.loc["T10", "source"] == "photo"


def test_expired_report_falls_back(tdir):
    T.add_report("a", "T09", "", "crowd", "none", datetime(2026, 12, 14, 11, 30), data_dir=tdir)
    ov = T.store_overview(T.load_trial(data_dir=tdir), MON_1210, set()).set_index("store_id")
    assert ov.loc["T09", "source"] == "baseline"


def test_sorted_by_wait_and_closed_last(tdir):
    ov = T.store_overview(T.load_trial(data_dir=tdir), MON_1210, set())
    open_ = ov[ov["status"] == "open"]
    assert list(open_["wait_min"]) == sorted(open_["wait_min"])
    assert ov.iloc[-1]["status"] != "open"
    assert ov.set_index("store_id").loc["T07", "status_text"] == "今日公休"   # 廚窗週一公休


# ---------------------------------------------------------------- 貨架與賣完時間

def test_shelf_needs_two_reporters_and_cooldown(tdir):
    at = datetime(2026, 12, 14, 12, 0)
    assert T.add_report("a", "T01", "bento", "shelf", "empty", at, data_dir=tdir)[0]
    ok, msg = T.add_report("a", "T01", "bento", "shelf", "empty", at, data_dir=tdir)
    assert not ok and "分鐘內" in msg
    d = T.load_trial(data_dir=tdir)
    assert T.level_status(d.reports, "shelf", "T01", "bento", MON_1210, T.SHELF_SEVERITY)["count"] == 1


def test_usual_sellout_from_reports_after_two_days(tdir):
    for day, hm in [(7, "12:10"), (8, "12:30")]:
        T.add_report("a", "T06", "bento", "shelf", "empty", datetime(2026, 12, day, *map(int, hm.split(":"))),
                     data_dir=tdir)
    d = T.load_trial(data_dir=tdir)
    t, src = T.usual_sellout(d, d.reports, "T06", "bento")
    assert src == "reports" and t in (time(12, 10), time(12, 30))


def test_usual_sellout_falls_back_to_estimate(tdir):
    d = T.load_trial(data_dir=tdir)
    assert T.usual_sellout(d, d.reports, "T06", "bento") == (time(12, 40), "estimate")


# ---------------------------------------------------------------- 飲食限制

def test_diet_filter():
    pork = {"pork": "yes", "beef": "no", "veg": "no", "spicy": "no", "inferred": "0"}
    egg = {"pork": "no", "beef": "no", "veg": "lacto", "spicy": "no", "inferred": "1"}
    buffet = {"pork": "opt", "beef": "opt", "veg": "opt", "spicy": "opt", "inferred": "1"}
    assert T.edible(pork, {"nopork"}) == (False, "含豬肉")
    assert T.edible(egg, {"lacto"})[0] and "推測" in T.edible(egg, {"lacto"})[1]
    assert not T.edible(egg, {"vegan"})[0]
    assert T.edible(buffet, {"vegan", "nopork"})[0]
    assert T.parse_diet("nopork,hack,lacto") == {"nopork", "lacto"}
    assert T.parse_diet("none") == set()


def test_store_without_edible_items_sorted_after(tdir):
    ov = T.store_overview(T.load_trial(data_dir=tdir), MON_1210, {"vegan"})
    open_ = ov[ov["status"] == "open"].reset_index(drop=True)
    no_fit = open_[(open_["store_type"] != "convenience") & (open_["edible_count"] == 0)]
    assert not no_fit.empty and no_fit.index.min() > open_[open_["store_type"] == "convenience"].index.max()


# ---------------------------------------------------------------- 照片

def test_blur_faces_reencodes_and_purge(tmp_path):
    import cv2
    img = np.full((400, 600, 3), 200, np.uint8)
    ok, buf = cv2.imencode(".png", img)
    jpeg, faces = T.blur_faces(buf.tobytes())
    assert jpeg[:2] == b"\xff\xd8" and faces == 0
    name = T.save_photo(jpeg, tmp_path)
    assert (tmp_path / name).exists()
    assert T.purge_photos((tmp_path / name).stat().st_mtime + 31 * 60, tmp_path) == 1
    assert not (tmp_path / name).exists()


def test_daily_quota(tmp_path):
    f = tmp_path / "u.json"
    assert all(T.use_quota(date(2026, 12, 14), f, limit=2) for _ in range(2))
    assert not T.use_quota(date(2026, 12, 14), f, limit=2)
    assert T.use_quota(date(2026, 12, 15), f, limit=2)   # 隔天重新計算


def test_parse_json_and_demo_fallback(monkeypatch):
    assert parse_json('```json\n{"people": 4}\n```') == {"people": 4}
    with pytest.raises(ValueError):
        parse_json("看不清楚")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    result, how = analyze_crowd(b"photo", "image/jpeg")
    assert "示範模式" in how and 0 <= result["people"] <= 12


def test_demo_reports_valid():
    T.write_demo_reports()
    d = T.load_trial("demo_reports.csv")
    assert d.errors == [] and len(d.reports) > 0
