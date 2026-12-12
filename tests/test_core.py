"""對應 spec.md 第 9 節的驗收測試。執行：python -m pytest"""
import sys
from datetime import datetime, time
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import (Dataset, Query, SellOutPredictor, current_listing, load_all, parse_query, recommend,  # noqa: E402
                  validate_inventory, validate_menu, validate_stores)

NOW = datetime(2026, 12, 7, 12, 0)  # 星期一


def make_dataset(inventory_rows, sales_rows=None):
    stores = pd.DataFrame([
        {"store_id": "S1", "store_name": "近的店", "store_type": "food_truck", "location": "A", "walk_minutes": 2,
         "open_time": time(11, 0), "close_time": time(14, 0)},
        {"store_id": "S2", "store_name": "遠的店", "store_type": "buffet", "location": "B", "walk_minutes": 8,
         "open_time": time(11, 0), "close_time": time(14, 0)},
    ])
    menu = pd.DataFrame([
        {"item_id": "M1", "store_id": "S1", "item_name": "便宜飯", "category": "rice", "price": 50},
        {"item_id": "M2", "store_id": "S1", "item_name": "貴的飯", "category": "rice", "price": 120},
        {"item_id": "M3", "store_id": "S2", "item_name": "遠的麵", "category": "noodle", "price": 60},
        {"item_id": "M4", "store_id": "S1", "item_name": "出清飯", "category": "rice", "price": 100},
    ])
    inventory = pd.DataFrame(inventory_rows, columns=["item_id", "quantity", "updated_at", "source", "discount_price"])
    sales = pd.DataFrame(sales_rows or [], columns=["date", "weekday", "time_slot", "item_id", "weather",
                                                    "is_break_peak", "sold"])
    return Dataset(stores, menu, inventory, sales)


def inv(item, qty, hhmm="11:55", discount=None):
    h, m = map(int, hhmm.split(":"))
    return [item, qty, NOW.replace(hour=h, minute=m), "manual", discount]


def run(ds, query, weather="sunny"):
    listing = current_listing(ds, SellOutPredictor(ds.sales), NOW, weather)
    return recommend(listing, query, NOW)


# --- 資料驗證 ---------------------------------------------------------------

def test_invalid_rows_are_reported_not_crashing():
    stores = pd.DataFrame([
        {"store_id": "S1", "store_name": "a", "store_type": "food_truck", "location": "x", "walk_minutes": "3",
         "open_time": "11:00", "close_time": "14:00"},
        {"store_id": "S2", "store_name": "b", "store_type": "spaceship", "location": "x", "walk_minutes": "3",
         "open_time": "11:00", "close_time": "14:00"},
        {"store_id": "S3", "store_name": "c", "store_type": "buffet", "location": "x", "walk_minutes": "-1",
         "open_time": "11:00", "close_time": "14:00"},
    ])
    ok, errors = validate_stores(stores)
    assert list(ok["store_id"]) == ["S1"]
    assert len(errors) == 2

    menu = pd.DataFrame([
        {"item_id": "M1", "store_id": "S1", "item_name": "a", "category": "rice", "price": "0"},
        {"item_id": "M2", "store_id": "S9", "item_name": "b", "category": "rice", "price": "50"},
        {"item_id": "M3", "store_id": "S1", "item_name": "c", "category": "rice", "price": "50"},
        {"item_id": "M3", "store_id": "S1", "item_name": "d", "category": "rice", "price": "50"},
    ])
    ok, errors = validate_menu(menu, {"S1"})
    assert list(ok["item_id"]) == ["M3"]
    assert len(errors) == 3  # 零價格、不存在的店家、重複代碼

    log = pd.DataFrame([
        {"item_id": "M3", "quantity": "-2", "updated_at": "2026-12-07 11:50", "source": "manual", "discount_price": ""},
        {"item_id": "M3", "quantity": "5", "updated_at": "昨天", "source": "manual", "discount_price": ""},
    ])
    ok, errors = validate_inventory(log, {"M3"})
    assert ok.empty and len(errors) == 2


def test_missing_files_give_message(tmp_path):
    ds = load_all(tmp_path)
    assert any("找不到資料檔" in e for e in ds.errors)
    assert ds.stores.empty


# --- 推薦篩選 ---------------------------------------------------------------

def test_recommendation_is_deterministic():
    ds = make_dataset([inv("M1", 5), inv("M2", 5), inv("M3", 5)])
    a, _ = run(ds, Query(200, None, 10))
    b, _ = run(ds, Query(200, None, 10))
    pd.testing.assert_frame_equal(a, b)


def test_budget_filter_keeps_discounted_items():
    ds = make_dataset([inv("M1", 5), inv("M2", 5), inv("M4", 5, discount=55)])
    ranked, excluded = run(ds, Query(60, None, 10))
    assert set(ranked["item_id"]) == {"M1", "M4"}  # M4 原價 100，出清 55 元在預算內
    assert "M2" in set(excluded["item_id"])


def test_distance_filter():
    ds = make_dataset([inv("M1", 5), inv("M3", 5)])
    ranked, _ = run(ds, Query(200, None, 3))
    assert list(ranked["item_id"]) == ["M1"]


def test_sold_out_and_sells_out_before_arrival_are_excluded():
    # M1 每 10 分鐘賣 10 份，剩 1 份：步行 2 分鐘抵達前就會賣完
    sales = [["2026-11-30", 0, "12:00", "M1", "sunny", True, 10]]
    ds = make_dataset([inv("M1", 1), inv("M2", 0)], sales)
    ranked, excluded = run(ds, Query(200, None, 10))
    assert ranked.empty
    reasons = dict(zip(excluded["item_id"], excluded["reason"]))
    assert reasons == {"M1": "預計抵達前售完", "M2": "已售完"}


def test_stale_data_flag():
    ds = make_dataset([inv("M1", 5, "11:20"), inv("M2", 5, "11:50")])
    listing = current_listing(ds, SellOutPredictor(ds.sales), NOW, "sunny")
    stale = dict(zip(listing["item_id"], listing["stale"]))
    assert stale == {"M1": True, "M2": False}


def test_scores_stay_between_0_and_100():
    ds = make_dataset([inv("M1", 5), inv("M4", 5, discount=10)])
    ranked, _ = run(ds, Query(200, None, 10))
    for col in ["fit_availability", "fit_price", "fit_distance", "fit_freshness", "score"]:
        assert ranked[col].between(0, 100).all()


# --- 售完預測 ---------------------------------------------------------------

def test_sellout_eta_uses_average_rate():
    sales = [["2026-11-30", 0, slot, "M1", "sunny", False, sold]
             for slot in ["12:00", "12:10", "12:20"] for sold in (2, 4)]  # 平均每 10 分鐘 3 份
    p = SellOutPredictor(pd.DataFrame(sales, columns=["date", "weekday", "time_slot", "item_id", "weather",
                                                      "is_break_peak", "sold"]))
    eta = p.predict_sellout("M1", 6, NOW, "sunny", NOW.replace(hour=14))
    assert eta == NOW.replace(minute=20)
    assert p.predict_sellout("M1", 100, NOW, "sunny", NOW.replace(hour=14)) is None


# --- 自然語言解析 -----------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("80 元內想吃飯，5 分鐘內走得到", Query(80, "rice", 5)),
    ("想吃便宜的麵，不想走太遠", Query(70, "noodle", 5)),
    ("早餐想吃麵包", Query(100, "bread", 10)),
    ("隨便", Query(100, None, 10)),
])
def test_parse_query(text, expected):
    assert parse_query(text) == expected


# --- 顧客回報 ---------------------------------------------------------------

from core import add_report, summarize_crowd_reports  # noqa: E402


def rpt(hhmm, session, store, item, kind, value):
    h, m = map(int, hhmm.split(":"))
    return {"reported_at": NOW.replace(hour=h, minute=m), "session_id": session, "store_id": store,
            "item_id": item, "kind": kind, "value": value}


def with_reports(ds, rows):
    ds.reports = pd.DataFrame(rows, columns=["reported_at", "session_id", "store_id", "item_id", "kind", "value"])
    return ds


def test_one_sold_out_report_only_warns_two_excludes():
    ds = with_reports(make_dataset([inv("M1", 5, "11:50")]), [rpt("11:58", "a", "S1", "M1", "stock", "sold_out")])
    ranked, _ = run(ds, Query(200, None, 10))
    assert list(ranked["item_id"]) == ["M1"]
    assert ranked.loc[0, "report_status"] == "sold_out" and ranked.loc[0, "report_count"] == 1

    ds.reports = pd.concat([ds.reports, pd.DataFrame([rpt("11:59", "b", "S1", "M1", "stock", "sold_out")])])
    ranked, excluded = run(ds, Query(200, None, 10))
    assert ranked.empty
    assert excluded.loc[0, "reason"] == "顧客回報已售完（2 人）"


def test_same_person_counts_once():
    ds = with_reports(make_dataset([inv("M1", 5, "11:50")]), [rpt("11:55", "a", "S1", "M1", "stock", "sold_out"),
                                                             rpt("11:58", "a", "S1", "M1", "stock", "sold_out")])
    ranked, _ = run(ds, Query(200, None, 10))
    assert ranked.loc[0, "report_count"] == 1


def test_store_update_overrides_older_reports():
    ds = with_reports(make_dataset([inv("M1", 5, "11:56")]), [rpt("11:52", "a", "S1", "M1", "stock", "sold_out"),
                                                             rpt("11:53", "b", "S1", "M1", "stock", "sold_out")])
    ranked, _ = run(ds, Query(200, None, 10))
    assert list(ranked["item_id"]) == ["M1"] and ranked.loc[0, "report_status"] is None


def test_old_reports_expire():
    ds = with_reports(make_dataset([inv("M1", 5, "11:00")]), [rpt("11:20", "a", "S1", "M1", "stock", "sold_out"),
                                                             rpt("11:25", "b", "S1", "M1", "stock", "sold_out")])
    ranked, _ = run(ds, Query(200, None, 10))  # 35、40 分鐘前的回報已失效
    assert list(ranked["item_id"]) == ["M1"]


def test_newer_reports_outweigh_older_ones():
    ds = with_reports(make_dataset([inv("M1", 5, "11:30")]), [rpt("11:35", "a", "S1", "M1", "stock", "plenty"),
                                                             rpt("11:58", "b", "S1", "M1", "stock", "low")])
    listing = current_listing(ds, SellOutPredictor(ds.sales), NOW, "sunny")
    assert listing.loc[0, "report_status"] == "low"


def test_low_stock_report_moves_eta_earlier():
    ds = with_reports(make_dataset([inv("M1", 50, "11:50")]), [rpt("11:58", "a", "S1", "M1", "stock", "low")])
    listing = current_listing(ds, SellOutPredictor(ds.sales), NOW, "sunny")
    assert listing.loc[0, "eta_model"] is None  # 沒有銷售資料，模型預測打烊前賣不完
    assert listing.loc[0, "eta"] == NOW.replace(minute=15)


def test_customer_report_counts_as_fresh_data():
    ds = with_reports(make_dataset([inv("M1", 5, "11:20")]), [rpt("11:58", "a", "S1", "M1", "stock", "plenty")])
    listing = current_listing(ds, SellOutPredictor(ds.sales), NOW, "sunny")
    assert not listing.loc[0, "stale"] and listing.loc[0, "fresh_age"] == 2


def test_queue_wait_uses_store_type_and_delays_pickup():
    ds = make_dataset([inv("M1", 1, "11:55")],
                      [["2026-11-30", 0, "12:00", "M1", "sunny", True, 1]])  # 每 10 分鐘賣 1 份 → 12:10 售完
    ranked, _ = run(ds, Query(200, None, 10))
    assert list(ranked["item_id"]) == ["M1"]  # 走 2 分鐘就到，來得及

    ds = with_reports(ds, [rpt("11:59", "a", "S1", "", "crowd", "medium")])  # 餐車排 8 人 × 1.5 分 = 12 分
    crowd = summarize_crowd_reports(ds.reports, ds.stores, NOW)
    assert crowd.loc[0, "wait_min"] == 12
    ranked, excluded = run(ds, Query(200, None, 10))
    assert ranked.empty and excluded.loc[0, "reason"] == "預計抵達前售完"


def test_shorter_queue_scores_higher():
    base = [inv("M1", 5, "11:55")]
    short = with_reports(make_dataset(base), [rpt("11:59", "a", "S1", "", "crowd", "none")])
    long_ = with_reports(make_dataset(base), [rpt("11:59", "a", "S1", "", "crowd", "long")])
    s1, _ = run(short, Query(200, None, 10))
    s2, _ = run(long_, Query(200, None, 10))
    assert s1.loc[0, "fit_wait"] == 100 and s1.loc[0, "score"] > s2.loc[0, "score"]


def test_add_report_cooldown_and_validation(tmp_path):
    ok, _ = add_report("a", "S1", "M1", "stock", "low", NOW, tmp_path)
    assert ok
    ok, msg = add_report("a", "S1", "M1", "stock", "sold_out", NOW.replace(minute=3), tmp_path)
    assert not ok and "5 分鐘" in msg
    assert add_report("b", "S1", "M1", "stock", "sold_out", NOW.replace(minute=3), tmp_path)[0]  # 別人可以
    assert add_report("a", "S1", "M1", "stock", "sold_out", NOW.replace(minute=6), tmp_path)[0]  # 冷卻結束
    assert add_report("a", "S1", "", "crowd", "short", NOW.replace(minute=3), tmp_path)[0]  # 不同項目
    assert not add_report("a", "S1", "M1", "stock", "maybe", NOW, tmp_path)[0]


def test_invalid_reports_are_reported_not_crashing(tmp_path):
    from core import validate_reports
    menu = pd.DataFrame([{"item_id": "M1", "store_id": "S1"}, {"item_id": "M2", "store_id": "S2"}])
    raw = pd.DataFrame([
        ["2026-12-07 11:50", "a", "S1", "M1", "stock", "low"],
        ["2026-12-07 11:50", "a", "S1", "M2", "stock", "low"],      # 餐點不屬於這家店
        ["2026-12-07 11:50", "a", "S1", "", "crowd", "huge"],       # 不接受的人潮值
        ["昨天", "a", "S1", "", "crowd", "none"],
        ["2026-12-07 11:50", "", "S1", "", "crowd", "none"],         # 沒有匿名代號
    ], columns=["reported_at", "session_id", "store_id", "item_id", "kind", "value"])
    ok, errors = validate_reports(raw, menu)
    assert len(ok) == 1 and len(errors) == 4
